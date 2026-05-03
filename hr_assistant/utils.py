# utils.py
from config import Config
from openai import OpenAI

client = OpenAI(base_url=Config.AI_API_URL, api_key=Config.AI_API_KEY)


class LLMHelper:

    @staticmethod
    def chat(messages):
        return client.chat.completions.create(
            model=Config.LLM_MODEL, messages=messages, stream=True
        )

    @staticmethod
    async def get_candidate_name(context):
        response = client.chat.completions.create(
            model=Config.LLM_MODEL_LOW,
            messages=[
                {
                    "role": "user",
                    "content": f"""
                    Dato il seguente contesto individua il nome e cognome del candidato e ritorna solo il nome e cognome del candidato. Quello che sto per fornirti è il curriculum vitae del candidato: {context}
                    """,
                }
            ],
        )
        return response.choices[0].message.content

    @staticmethod
    async def get_db_stats(context):
        response = client.chat.completions.create(
            model=Config.LLM_MODEL_LOW,
            messages=[
                {
                    "role": "user",
                    "content": f"""
                    Il tuo compito è quello di descrivere in modo testuale, ma sintetico, le statistiche legate al database dei frammenti indicizzati da questo sistema. Ecco le informazioni necessarie per le statistiche da fornire: {context}
                    """,
                }
            ],
        )
        return response.choices[0].message.content

    @staticmethod
    def classify_intent(user_question):
        """
        Chiede all'LLM di classificare l'intenzione dell'utente.
        Ritorna solo "search_cv" o "info_cv".
        """
        intent_prompt = f"""
        Sei un assistente AI che aiuta a elaborare domande sugli annunci di lavoro.
        Classifica la seguente richiesta dell'utente in una delle due categorie:
        - "search_cv": Se l'utente sta cercando un candidato con determinate competenze.
        - "info_cv": Se l'utente sta chiedendo informazioni su un candidato già trovato.

        Domanda dell'utente: "{user_question}"
        
        Rispondi solo con "search_cv" o "info_cv", senza aggiungere altro testo.
        """
        response = client.chat.completions.create(
            model=Config.LLM_MODEL,
            messages=[{"role": "user", "content": intent_prompt}]
        )
        return response.choices[0].message.content.strip().lower()

    @staticmethod
    def create_prompt(context, question, candidate_name):
        return f"""
            Dato il seguente contesto: 
            [[[
            {context}
            ]]].
            Rispondi alla domanda dell'utente: [[[ {question} ]]].
            Spiega che nel file individuato c'è il profilo più adatto. 
            Assicurati di nominare il nome del file.
            Assicurati di indicare il nome del candidato: [[[ {candidate_name} ]]].
            Argomenta la scelta utilizzando il contenuto del testo individuato nel contesto.
        """