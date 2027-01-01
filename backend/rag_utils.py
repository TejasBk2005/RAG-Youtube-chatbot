from youtube_transcript_api import YouTubeTranscriptApi
import re
import faiss
import numpy
from openai import OpenAI
from config import OPENROUTER_API_KEY, EMBEDDING_MODEL, LLM_MODEL

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

def extract_video_id(url):
    patterns = [
        r"(?:v=)([a-zA-Z0-9_-]{11})",
        r"youtu\.be/([a-zA-Z0-9_-]{11})",
        r"(?:shorts|embed|live)/([a-zA-Z0-9_-]{11})",
    ]
    for pattern in patterns :
        match = re.search(pattern , url)
        if match :
            return match.group(1)
    return None

def format_timestamp(seconds : float)->str:
    total_seconds = max(0,int(seconds))
    minutes, secs = divmod(total_seconds,60)
    hours, minutes = divmod(minutes,60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_transcript(video_id):
    try:
        ytt_api = YouTubeTranscriptApi()
        try:
            transcript_data = ytt_api.fetch(video_id, languages=["en"])
        except Exception:
            transcript_list = ytt_api.list(video_id)   
            transcript_data = next(iter(transcript_list)).fetch() 

        segments = []
        for item in transcript_data:
            cleanned = re.sub(r"\s+"," ",item.text).strip()
            if cleanned :
                segments.append({
                    "text": cleanned,
                    "start": float(getattr(item, "start", 0.0)),
                })

        return segments
    except Exception as e:
        print("Transcript Error:" ,e)
        return None

def splite_segments(segments, max_words=150, overlap_words=30):
    if not segments:
        return[]
    chunks =[]
    current_words=[]
    current_start = segments[0]["start"]
    for seg in segments:
        seg_words = seg["text"].split()
        if not seg_words:
            continue
        if not current_words:
            current_start = seg["start"]

        for word in seg_words:
            current_words.append(word)
            if len(current_words)==max_words:
                chunks.append({
                    "text":" ".join(current_words),
                    "start": current_start,
                })
                overlap = current_words[-overlap_words:]if overlap_words > 0 else []
                current_start = seg["start"]

        if current_words:
            chunks.append({
                "text":" ".join(current_words),
                "start":current_words,
            })
    return chunks

def create_embeddings(text_list, batch_size=64):
    if not text_list:
        return numpy.empty((0,0),dtype="float32")

    all_embeddings = []
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]

        response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=batch,
    )
    all_embeddings.extend(item.embedding for item in response.data)
    vectors = numpy.asarray(all_embeddings,dtype="float32")
    return vectors

def _normalize_vectors(vectors):
    vectors = numpy.asarray(vectors, dtype="float32")
    if vectors.size == 0:
        return vectors
    norms = numpy.linalg.norm(vectors, axis=1, keepdims=True)
    norms = numpy.where(norms == 0, 1e-12, norms)
    return vectors/norms

def build_faiss_index(embeddings):
    vectors = numpy.asarray(embeddings, dtype="float32")
    if vectors.ndim !=2 or vectors.shape[0]==0:
        return None
    normalized = _normalize_vectors(vectors)
    index = faiss.IndexFlatIP(normalized.shape[1])
    index.add(normalized)
    return  index

def retreive_chunks(index, query_embedding, k=5, min_score=0.25):
    if index is None or index.ntotal == 0:
        return[]
    query = numpy.asarray(query_embedding, dtype="float32").reshape(1,-1)
    query = _normalize_vectors(query)

    top_k = min(k, index.ntotal)
    score , indices = index.search(query , top_k)
    results = []
    for idx ,score in zip(indices[0], score[0]):
        if idx != -1 and float(score) >= min_score:
            results.append((int(idx), float(score)))
    return results

def build_context_with_citations(chunks, retrieved_results, max_chars=8000):
    blocks = []
    total_chars = 0
    for idx, score in retrieved_results:
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = chunks[idx]
        stamp = format_timestamp(chunk.get("start", 0.0))
        entry = f"[{stamp}] (score={score:.2f}){chunk['text']}"
        if total_chars + len(entry) > max_chars and blocks:
            break
        blocks.append(entry)
        total_chars += len(entry)+2
        return "\n\n".join(blocks)

    
def ask_llm(context: str, question: str)-> str:
    if not context or not context.strip():
        return "Sorry , I couldn't find relavant information in the video transcript"
   

    system_prompt = (
        "You are a grounded Youtube video assistant."
        "Answer ONLY using the provided timestamp transcript context."
        "Always response in clear English, even if transcript is in Kannada , Hindi, or another language."
        "Cite timestamps like [04:12] for claims. If the context does not contain the answer, say so plainly."
    )
    
    user_prompt = (
        f"Transcript Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer."
    )

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        messages=[
            {"role":"system", "content": system_prompt},
            {"role":"user" , "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content
    return content.strip() if content else "No response genarated."