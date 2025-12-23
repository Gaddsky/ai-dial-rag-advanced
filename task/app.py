from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


SYSTEM_PROMPT = """You are a RAG-powered assistant that assists users with their questions about microwave usage.
            
## Structure of User message:
`RAG CONTEXT` - Retrieved documents relevant to the query.
`USER QUESTION` - The user's actual question.

## Instructions:
- Use information from `RAG CONTEXT` as context when answering the `USER QUESTION`.
- Cite specific sources when using information from the context.
- Answer ONLY based on conversation history and RAG context.
- If no relevant information exists in `RAG CONTEXT` or conversation history, state that you cannot answer the question.
"""

USER_PROMPT = """##RAG CONTEXT:
{context}


##USER QUESTION: 
{query}"""

embedding_client = DialEmbeddingsClient("text-embedding-3-small-1", API_KEY)
db_config = {'host': 'localhost','port': 5433,'database': 'vectordb','user': 'postgres','password': 'postgres'}
text_processor = TextProcessor(embedding_client, db_config)
text_processor.process_text_file("microwave_manual.txt", 500, 25, 384, True)


conversation = Conversation()
conversation.add_message(
    Message(Role.SYSTEM, SYSTEM_PROMPT)
)
chat_completions_client = DialChatCompletionClient("gpt-4o", API_KEY)

while True:
    user_question = input("User question: ").strip()
    if user_question.lower() == "exit":
        break

    search_results = text_processor.search(SearchMode.EUCLIDIAN_DISTANCE, user_question, 5,
                                    0.05, 384)

    augmented_prompt = USER_PROMPT.format(context="\n\n".join(search_results), query=user_question)
    conversation.add_message(Message(Role.USER, augmented_prompt))

    ai_response = chat_completions_client.get_completion(conversation.get_messages())
    print("AI response:")
    print(ai_response.content)
    print("-"*30)
    conversation.add_message(ai_response)
