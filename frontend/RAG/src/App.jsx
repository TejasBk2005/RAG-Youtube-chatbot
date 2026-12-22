import { useState } from "react";
import {processVideo, askQuestion} from "./api"
import "./App.css"

function App(){
  const [url, setUrl] = useState("");
  const [question, setQuestion] = useState("")
  const [chat, setChats] = useState([])
  const [loading, setLoading] = useState(false)

  const handleProcess = async () =>{
    if (!url){
      alert("Enter Youtube URL")
      return
    }
    setLoading(true)
    
    try{
      await processVideo(url)
      alert("Video processed sucessfully")
    }
    catch{
      alert("Error processing video")
    }
    setLoading(false)
  }

  const handleQuestion = async () => {
    if(!question)return
    setLoading(true)

    try{
      const res = await askQuestion(question)
      setChats([...chat, {
        q:question,
        a: res.data.answer || res.data.error || "No answer received"
      }])
      setQuestion(" ")
    }
    catch{
      alert("Error getting answer")
    }
    setLoading(false)
  }
return(
  <div className="main">
  <div className="container">
    <h1>Youtube RAG Chatbot</h1>
    <div className="input-container">
      <input className="input" type="text"
      placeholder="Paste your URL"
      value={url}
      onChange={(e)=>setUrl(e.target.value)}/>
      <button className="button" onClick={handleProcess}>{loading? "Processing Video..." : "Process"}</button>
    </div>
    <div className="input-container2">
      <input className="input" type="text"
      placeholder="Ask question"
      value={question}
      onChange={(e)=>setQuestion(e.target.value)}/>
      <button className="button" onClick={handleQuestion} disabled={loading}>{loading ? "Thinking...":"Ask"}</button>
    </div>
    <div className="chat-container">
      {chat.map((c, i)=>(
        <div key={i} className="chat-message">
          <p>You: {c.q}</p>
          <p>AI: {c.a}</p>
        </div>
      ))}
    </div>

  </div>
  </div>
)

} 
export default App