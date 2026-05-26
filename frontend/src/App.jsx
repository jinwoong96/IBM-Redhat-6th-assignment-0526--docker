import { useState } from "react";
import axios from "axios";

function App() {
  const [text, setText] = useState("");
  const [file, setFile] = useState(null);
  const [resultImage, setResultImage] = useState(null);
  const [loading, setLoading] = useState(false);

  const handlePredict = async (e) => {
    e.preventDefault();

    if (!file) {
      alert("이미지를 선택해주세요.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
      setLoading(true);
      setResultImage(null);

      const res = await axios.post(
        `http://localhost:8000/predict/?text=${encodeURIComponent(text)}`,
        formData,
        {
          responseType: "blob",
          headers: {
            "Content-Type": "multipart/form-data",
          },
        }
      );

      const imageUrl = URL.createObjectURL(res.data);
      setResultImage(imageUrl);
    } catch (err) {
      console.error(err);
      alert("예측 요청 중 오류가 발생했습니다.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ padding: "30px", maxWidth: "800px", margin: "0 auto" }}>
      <h1>YOLO + CLIP 이미지 탐지</h1>

      <form onSubmit={handlePredict}>
        <div style={{ marginBottom: "16px" }}>
          <label>텍스트 입력</label>
          <br />
          <input
            type="text"
            value={text}
            placeholder="예: a photo of rabbit"
            onChange={(e) => setText(e.target.value)}
            style={{ width: "100%", padding: "10px", marginTop: "6px" }}
          />
        </div>

        <div style={{ marginBottom: "16px" }}>
          <label>이미지 선택</label>
          <br />
          <input
            type="file"
            accept="image/*"
            onChange={(e) => setFile(e.target.files[0])}
            style={{ marginTop: "6px" }}
          />
        </div>

        <button type="submit" disabled={loading}>
          {loading ? "분석 중..." : "예측 실행"}
        </button>
      </form>

      {resultImage && (
        <div style={{ marginTop: "30px" }}>
          <h2>결과 이미지</h2>
          <img
            src={resultImage}
            alt="prediction result"
            style={{
              maxWidth: "100%",
              border: "1px solid #ddd",
              borderRadius: "8px",
            }}
          />
        </div>
      )}
    </div>
  );
}

export default App;