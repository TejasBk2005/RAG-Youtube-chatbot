import axios from "axios"
const API = "http://127.0.0.1:8000"

export const processVideo = async (url) => {
    return axios.post(`${API}/process_video`, null, {
        params : {url}
    })
}
export const askQuestion = async (question) => {
    return axios.post(`${API}/ask`, null, {
        params : {question}
    })
}