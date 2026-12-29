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


def build_faiss_index(embeddings):
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return  index

def retreive_chunks(index, query_embedding, k=3):
    distances, indices = index.search(
        numpy.array([query_embedding]).astype("float32"),k
    )
    return indices[0]

def ask_llm(context, question):
    if not context.strip():
        return "Sorry , I couldn't find relavant information in the video transcript"
    context = context[:6000]

    prompt = f""" Yor are an AI assistant answering question about a Youtube video.
    The transcript may be in any language (Kannada, Hindi , English ,etc).
    Always answer in english using the provided context.
    
    Transcript Context: {context}
    Question: {question}

    Answer clearly in English: """

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role":"system", "content":"You answer question about youtube videos."},
            {"role":"user" , "content": prompt}
        ]
    )
    return response.choices[0].message.content