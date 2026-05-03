import os
import chainlit as cl
from document_processor import DocumentProcessor
from database import Database
from config import Config
from utils import LLMHelper

db = Database()

# Process documents
added, updated, removed = DocumentProcessor.process_documents(db)
print(f"Document sync complete: {added} added, {updated} updated, {removed} removed")


@cl.action_callback("db_stats")
async def on_db_stats(action: cl.Action):
    db_info = db.get_stats()
    response = await LLMHelper.get_db_stats(db_info)
    await cl.Message(response).send()


@cl.action_callback("db_reindex")
async def on_db_reindex(action: cl.Action):
    added, updated, removed = DocumentProcessor.process_documents(db)
    message = f"DB reindicizzato con successo. Document sync complete: {added} added, {updated} updated, {removed} removed"
    await cl.Message(message).send()


@cl.on_chat_start
async def start():
    actions = [
        cl.Action(
            name="db_stats",
            icon="chart-pie",
            payload={"value": "db_stats"},
            label="Statistiche DB",
        ),
        cl.Action(
            name="db_reindex",
            icon="list-restart",
            payload={"value": "db_reindex"},
            label="Reindex DB",
        ),
    ]

    await cl.Message(content="Informazioni del sistema:", actions=actions).send()

    cl.user_session.set(
        "messages",
        [
            {
                "role": "system",
                "content": """
                    Sei un assistente specializzato nel mondo HR, rispondi in modo professionale, sintetico e pragmatico.
                    Il tuo ruolo è individuare il candidato ideale rispetto alle richieste dell'utente.
                """,
            }
        ],
    )


@cl.on_message
async def handle_message(message: cl.Message):
    user_question = message.content

    # 1. Classifica l'intento dell'utente
    intent = LLMHelper.classify_intent(user_question)

    messages = cl.user_session.get("messages", [])

    # 2. Se l'intent è cercare un nuovo CV
    if intent == "search_cv":
        results = db.query(user_question)

        if not results or not results["documents"]:
            error_message = (
                "Nessun curriculum trovato per la tua richiesta.\n"
                "Suggerimenti:\n"
                "- Prova con parole chiave più specifiche\n"
                "- Invia una nuova richiesta con dettagli aggiuntivi"
            )
            await cl.Message(content=error_message).send()
            return

        filename = results["metadatas"][0][0]["source"]
        context_lines = DocumentProcessor.read_first_lines(
            os.path.join(Config.DOCUMENTS_DIR, filename), 20
        )

        context = (
            f"Nome file: {filename}\n"
            f"Estratto dal CV:\n"
            f"```{results['documents'][0][0]}```"
        )

        prompt = LLMHelper.create_prompt(context, user_question, context_lines)
        messages.append({"role": "user", "content": prompt})

        response_message = cl.Message(content="")
        await response_message.send()

        try:
            stream = LLMHelper.chat(messages)
            for chunk in stream:
                await response_message.stream_token(
                    str(chunk.choices[0].delta.content or "")
                )

            messages.append({"role": "assistant", "content": response_message.content})
            await response_message.update()

            # Salva il contesto per eventuali follow-up
            cl.user_session.set("last_cv_context", context)
            cl.user_session.set("last_cv_header", context_lines)

        except Exception as e:
            error_message = f"Errore interno: {str(e)}"
            await cl.Message(content=error_message).send()
            print(error_message)

    # 3. Se l'intent è chiedere info su un CV già trovato
    elif intent == "info_cv":
        context = cl.user_session.get("last_cv_context", "")
        header = cl.user_session.get("last_cv_header", "")

        if not context:
            error_message = (
                "Non ci sono CV recenti a cui fare riferimento.\n"
                "Prova prima a cercare un candidato."
            )
            await cl.Message(content=error_message).send()
            return

        prompt = LLMHelper.create_prompt(context, user_question, header)
        messages.append({"role": "user", "content": prompt})

        response_message = cl.Message(content="")
        await response_message.send()

        try:
            stream = LLMHelper.chat(messages)
            for chunk in stream:
                await response_message.stream_token(
                    str(chunk.choices[0].delta.content or "")
                )

            messages.append({"role": "assistant", "content": response_message.content})
            await response_message.update()

        except Exception as e:
            error_message = f"Errore interno: {str(e)}"
            await cl.Message(content=error_message).send()
            print(error_message)

    else:
        await cl.Message(content="Non ho capito la tua richiesta. Puoi riformularla?").send()

    cl.user_session.set("messages", messages)