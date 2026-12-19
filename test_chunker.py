
from backend.app.services.text_chunker import split_text_into_chunks


# Test 1: Empty document
print("TEST 1: Empty document")

chunks = split_text_into_chunks("")

print("Chunks:", chunks)


# Test 2: Short document
print("\nTEST 2: Short document")

chunks = split_text_into_chunks(
    "Python is easy to learn",
    chunk_size=10,
    overlap=2
)

print("Chunks:", chunks)


# Test 3: Invalid configuration
print("\nTEST 3: Invalid configuration")

try:
    split_text_into_chunks(
        "Python programming",
        chunk_size=5,
        overlap=5
    )
except ValueError as error:
    print("Error handled:", error)


print("\nAll tests completed!")
