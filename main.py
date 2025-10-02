import openai
import numpy as np

# Set your OpenAI API key
# You can set this as an environment variable: export OPENAI_API_KEY="your-api-key-here"
# Or uncomment and add it directly (not recommended for production):
# openai.api_key = "your-api-key-here"

dataset = []
VECTOR_DB = []

# Load your data file (change this to any .txt file)
DATA_FILE = 'cat-facts.txt'  # Change this to your data file

with open(DATA_FILE, 'r') as file:
  dataset = file.readlines()
  print(f'Loaded {len(dataset)} entries from {DATA_FILE}')

def construct_vector_database():
  for chunk in dataset:
    add_chunk_to_database(chunk)
  print(f'Added {len(VECTOR_DB)} chunks to database\n')

def add_chunk_to_database(chunk):
  embedding = openai.Embedding.create(
    input=chunk,
    model="text-embedding-3-small"
  )
  VECTOR_DB.append((chunk, embedding.data[0].embedding))


def main():
  # Build the vector database once
  print("Building vector database...")  
  construct_vector_database()

  # Continuous prompting loop
  print("Ask me anything about the loaded data! (Type 'quit' or 'exit' to stop)")
  print('=' * 100)
  
  while True:
    try:
      query = input("\nYour question: ").strip()
      
      # Allow user to exit
      if query.lower() in ['quit', 'exit', 'q']:
        print("Goodbye!")
        break
      
      # Skip empty queries
      if not query:
        continue
      
      # Search the database
      results = search_database(query)
      results.sort(key=lambda x: x[1], reverse=True)
      
      print(f'\nTop 5 relevant results:')
      print('-' * 100)
      for i, result in enumerate(results[:5], 1):
        print(f"{i}. {result[0].strip()} (similarity: {result[1]:.4f})")
      print('-' * 100)

      # Get AI response
      print("\nAnswer:")
      response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
          {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided context. Use only the information from the context to answer questions."},
          {"role": "user", "content": f"Question: {query}\n\nContext:\n" + "\n".join([result[0] for result in results[:5]])},
        ]
      )
      print(response.choices[0].message.content)
      print('=' * 100)
      
    except KeyboardInterrupt:
      print("\n\nGoodbye!")
      break
    except Exception as e:
      print(f"\nError: {e}")
      print("Please try again.")
      continue


def search_database(query):
  query_embedding = openai.Embedding.create(
    input=query,
    model="text-embedding-3-small"
  )
  query_embedding = query_embedding.data[0].embedding
  results = []
  for chunk, embedding in VECTOR_DB:
    similarity = cosine_similarity(embedding, query_embedding)
    results.append((chunk, similarity))
  return results

def cosine_similarity(a, b):
  return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

if __name__ == "__main__":  
  main()