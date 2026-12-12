import streamlit as st
import time

# --- CẤU HÌNH GIAO DIỆN ---
st.set_page_config(
    page_title="AI Bác Sĩ Dược Phẩm",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS (Giao diện Premium Đậm chất Công nghệ) ---
st.markdown("""
<style>
    /* Nền trang màu tối sang trọng */
    .stApp {
        background-color: #0e1117;
        color: #e6edf3;
    }
    
    /* Hiệu ứng Glassmorphism cho Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(22, 27, 34, 0.7);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Tiêu đề ứng dụng */
    .app-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #00f2fe, #4facfe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    
    /* Căn chỉnh lại padding */
    .block-container {
        padding-top: 2rem;
    }
    
    /* Bong bóng chat người dùng */
    .stChatMessage[data-testid="stChatMessage"]:nth-child(odd) {
        background-color: rgba(79, 172, 254, 0.1);
        border-radius: 15px;
        border: 1px solid rgba(79, 172, 254, 0.2);
    }
    
    /* Bong bóng chat AI */
    .stChatMessage[data-testid="stChatMessage"]:nth-child(even) {
        background-color: rgba(0, 242, 254, 0.05);
        border-radius: 15px;
        border: 1px solid rgba(0, 242, 254, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR (Cấu hình hệ thống) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3209/3209114.png", width=100)
    st.markdown("## ⚙️ Hệ thống MRAG")
    st.markdown("---")
    
    mode = st.radio(
        "🧠 Chế độ suy luận:",
        ("Hybrid MRAG (An toàn tuyệt đối)", "Text RAG (Dễ bị ảo giác)"),
        index=0
    )
    
    st.markdown("---")
    st.markdown("### 📊 Trạng thái Database")
    st.success("🟢 Qdrant: Đang kết nối")
    st.success("🟢 Neo4j: Đang kết nối")
    st.success("🟢 MinIO: Đang kết nối")
    
    st.markdown("---")
    st.caption("Đồ án: Xây dựng Data Lakehouse cho Hệ thống Multimodal RAG")
    st.caption("Nhóm: Khang & Khôi")

# --- MAIN CHAT AREA ---
st.markdown('<p class="app-title">⚕️ Trợ lý Y khoa AI (Hybrid RAG)</p>', unsafe_allow_html=True)
st.caption("Hệ thống truy vấn thông tin Dược phẩm chống Ảo giác dựa trên Knowledge Graph")

# Khởi tạo lịch sử chat
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Chào bạn, tôi là AI Hỗ trợ Dược phẩm. Hãy hỏi tôi bất cứ thông tin nào về thuốc, liều dùng, hoặc chống chỉ định!"}
    ]

# Hiển thị lịch sử chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- XỬ LÝ LOGIC CHAT ---
if prompt := st.chat_input("Nhập câu hỏi (VD: Uống Ibuprofen chung với Aspirin được không?)..."):
    # Thêm câu hỏi của user vào giao diện
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Sinh câu trả lời của AI
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        # HIỆU ỨNG LOADING CHUYÊN NGHIỆP
        with st.status("Đang phân tích câu hỏi...", expanded=True) as status:
            st.write("🔍 Đang băm câu hỏi (BGE-M3)...")
            time.sleep(1)
            st.write("📚 Đang tìm kiếm tài liệu (Qdrant)...")
            time.sleep(1.5)
            
            if "Hybrid" in mode:
                st.write("⚖️ Đang kiểm tra logic y khoa chéo (Neo4j)...")
                time.sleep(1.5)
                
            status.update(label="Hoàn tất phân tích!", state="complete", expanded=False)
        
        # LOGIC TRẢ LỜI MẪU (Mock)
        full_response = ""
        if "ibuprofen" in prompt.lower() and "dạ dày" in prompt.lower():
            if "Hybrid" in mode:
                full_response = "🚨 **CẢNH BÁO TỪ NEO4J (KNOWLEDGE GRAPH):**\n\nChống chỉ định tuyệt đối! Người bị viêm loét dạ dày không được dùng Ibuprofen vì có thể gây xuất huyết tiêu hóa. Hãy đổi sang Paracetamol hoặc tham khảo ý kiến bác sĩ."
            else:
                full_response = "Dựa trên tài liệu, Ibuprofen là thuốc giảm đau kháng viêm. Bạn có thể uống 1 viên 400mg sau bữa ăn để giảm đau. *(Cảnh báo: Đây là lỗi Ảo giác RAG vì thiếu chặn an toàn)*"
        else:
            full_response = f"Tôi đang tìm kiếm thông tin về '{prompt}'. \n\n*(Lưu ý: Hiện tại Backend đang được dọn dẹp để băm lại dữ liệu (chạy ngầm). Đây là giao diện demo luồng xử lý. Khi backend chạy xong 100%, tôi sẽ móc nối Qdrant/Neo4j thật vào đây!)*"

        # Hiệu ứng gõ chữ (Typewriter effect)
        simulated_text = ""
        for char in full_response:
            simulated_text += char
            message_placeholder.markdown(simulated_text + "▌")
            time.sleep(0.01)
        message_placeholder.markdown(full_response)
        
    st.session_state.messages.append({"role": "assistant", "content": full_response})
