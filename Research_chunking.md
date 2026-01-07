# Research chunking

## Overview - Tổng quan

Retrieval-Augmented Generation (RAG) kết hợp mô hình ngôn ngữ (LLM) với cơ sở tri thức bên ngoài. Các tài liệu tham khảo (vector database) được lưu dưới dạng nhiều chunk nhỏ thay vì một văn bản dài, để đảm bảo thông tin phù hợp với giới hạn ngữ cảnh của mô hình  nhúng và mô hình sinh văn bản.

Nếu chia không hợp lý, nếu chunk quá dài mất đi đặc trưng, nếu chunk quá ngắn mất ngữ cảnh.

Vì vậy, việc lựa chọn chiến lược chunking phù hợp rất quan trọng: ảnh hưởng đến độ chính xác khi truy vấn và chất lượng câu trả lời. 

## Tổng hợp các phương pháp chunking chính và ưu điểm, nhược điểm và các nghiên cứu liên quan.

### Phương pháp chunking truyền thống

- **Fixed-length chunking (theo độ dài cố định):**
    - Chia văn bản thành các khối đều nhau dựa trên ký tự hay số lượng token nhất định.
    - Ưu điểm: Triển khai đơn gian, dễ lập chỉ mục.
    - Nhược điểm: Có thể làm mất ý nghĩa, cắt câu, mất ngữ cảnh. Đồng thời thiếu linh hoạt với nội dung phức tạp: thông tin quan trọng có thể trải dài qua nhiều chunk nhỏ, làm giảm truy suất.
- **Sentence-based (theo câu):**
    - Mỗi chunk bao gồm một hoặc vài câu hoàn chỉnh, xác định ranh giới theo dấu chấm hoặc các công cụ NLP.
    - Ưu điểm: Giữ nguyên tính toàn vẹn của câu, duy trì ngữ cảnh cục bộ.
    - Nhược điểm: Câu đơn thường ngắn, không đủ ngữ cảnh cho câu hỏi phức tạp. Độ dài câu thay đổi nên kích thước chunk không đồng nhất.
- **Paragraph-based (theo đoạn văn):**
    - Chia văn bản theo đoạn
    - Ưu điểm: Mỗi đoạn thường có một ý nghĩa trọn vẹn, cung cấp ngữ cảnh phong phú hơn sentence-based, rõ ràng với bản văn có cấu trúc.
    - Nhược điểm: Độ dài không đồng nhất, một số đoạn quá dài vượt quá giới hạn token, quá ngắn thì mất ngữ cảnh.

### Phương pháp chunking nâng cao

- **Sliding Window/Overlapping:**
    - Sử dụng “cửa số trượt” để tạo các chunk lồng nhau. Với kích thước khối cố định N và bước trượt nhỏ hơn N mỗi chunk sẽ có một phần nội dung chung với chunk trước đó.
    - Ưu điểm: Đảm bảo lưu thông tin ở rìa, duy trì tính liên trục của ngữ cảnh, hữu ích trong các văn bản phức tạp cần bối cảnh liên tục.
    - Nhược điểm: Trùng lặp nội dung giữa các chunk, tăng chi phí lưu trữ và xử lý. Nếu dữ liệu chồng lấn càng lớn thì yêu cầu truy suất càng cao cần xử lý thêm để loại bỏ thông tin dư thừa.
- **Semantic chunking (dựa trên ngữ cảnh):**
    - Chia văn bản dựa trên nội dung chủ đề, ý nghĩa từng đoạn, sử dụng vector embedding để phát hiện khi nào đổi chủ đề.
    - Ưu điểm: Các chunk thu được ý nghĩa cao, khớp chủ đề, tăng độ chính xác truy vấn ngữ nghĩa, thích nghi cấu trúc tự nhiên của văn bản và không bị giới hạn bởi độ dài cứng.
    - Nhược điểm: Phức tạp, tốn tài nguyên nếu ngưỡng phân cách không hợp lý có thể bị lẫn nhiều chủ đề.
- **Recursive chunking (đệ quy):**
    - Thực hiện phân chia theo thứ tự phân cấp, theo heading, sau đó theo đoạn, theo câu rồi đến từ…Langchain cung cấp `RecursiveCharacterTextSplitter` dùng danh sách phân cách như `["\n\n", "\n", " ", ""]` để tách lần lượt tại dấu xuống dòng kép (đoạn), xuống dòng và khoảng trắng.
    - Ưu điểm: giữ được cấu trúc cấp bậc, phù hợp với tài liệu có cấu trúc, tự động phân tách mức lớn đến nhỏ.
    - Nhược điểm: Triển khai phức tạp hơn fixed-size nếu văn bản thiếu ký tự phân tách rõ ràng, mất cục bộ nếu phân nhỏ quá mức.
- **Graph-based chunking (đồ thị tri thức):**
    - Sử dụng mô hình ngôn ngữ để trích xuất thực thể và mối quan hệ trong văn bản, từ đó xây dựng đồ thị và xác định ranh giới chunk
    - Ưu điểm: Hiệu quả khi dữ liệu có tính liên kết cao hoặc cần trả lời truy vấn số liệu phức tạp (số liệu thống kê, thông tin liên quan giữa các thực thể)
    - Nhược điểm: Rất phức tạp và tốn kém, yêu cầu sử dụng mô hình lớn để xây đồ thị.

## Evaluation Metrics - Tiêu chí đánh giá

### Coherence - Tính mạch lạc

- Sử dụng mô hình **BGE-M3** để tính toán độ tương đồng Cosine (sim) giữa các câu trong chunk và giữa các chunk liên tiếp.
- *Mục tiêu:* Đảm bảo mỗi chunk là một đơn vị nội dung nhất quán, không bị loãng ý.

### **Boundary Quality - Chất lượng ranh giới**

- Đánh giá dựa trên các biểu thức chính quy (**Regex**) để xác định điểm cắt có rơi vào cuối đoạn (`\n\n`), cuối câu (`.` ) hay bị cắt ngang từ.
- *Mục tiêu:* Tránh việc mất mát thông tin hoặc làm hỏng cấu trúc câu, giúp mô hình nhúng (Embedding) làm việc hiệu quả nhất.

### **Information Density - Mật độ thông tin**

- Đo lường độ đa dạng từ vựng (Lexical Diversity) và mật độ thực thể (Entity Density) thông qua thư viện **NLTK**.

### Chỉ số thống kê và phạt

- Theo dõi độ lệch chuẩn của độ dài chunk để đảm bảo tính ổn định cho Vector Database.
- Áp dụng hình phạt **Bad Boundary Penalty** cho các phương pháp cắt vụn văn bản.

### **Bảng Trọng số Đánh giá Tổng hợp**

| **Tiêu chí** | **Trọng số** | **Giải thích** |
| --- | --- | --- |
| **Boundary Quality** | **40%** | Quan trọng nhất. Ưu tiên cắt "sạch" (không đứt từ, đứt câu) để giữ cho Vector Embedding không bị nhiễu. |
| **Coherence** | **25%** | Đảm bảo các câu trong chunk có cùng ngữ nghĩa. |
| **Information Density** | **20%** | Đánh giá giá trị của nội dung (độ đa dạng từ vựng, mật độ thực thể). |
| **Boundary Penalty** | **15%** | Hình phạt. Trừ điểm trực tiếp nếu tỷ lệ ranh giới xấu (Bad Boundary) cao.  |

## Áp dụng thực tiễn phương pháp chunking

**Bảng tổng hợp**

| **Các loại chunking** | **Cấu hình và cơ chế**  | **Áp dụng (Thực tế & Lý thuyết)** | **Không nên dùng (Dựa trên Benchmark)** | **Kết quả Thực nghiệm (Avg Score)** |
| --- | --- | --- | --- | --- |
| **1. Fixed-length** | Kích thước: 200 và 500 ký tự (Characters). Cắt cứng tại vị trí ký tự thứ N bất kể nội dung. | Chỉ dùng cho dữ liệu cực kỳ đơn giản (FAQ ngắn), làm Baseline so sánh. | Văn bản dài, nhiều chủ đề. Bị phạt nặng vì cắt ngang câu/từ (Boundary Score thấp). | **0.31 - 0.34** (Rất thấp) |
| **2. Sentence-based** | Số lượng: 2 và 3 câu. Sử dụng thư viện `NLTK` để tách câu (Sentence Tokenizer). | Blog, Wiki, văn bản có cấu trúc câu rõ ràng. Tối ưu cho tốc độ và sự ổn định. | Các câu hỏi yêu cầu Reasoning sâu sắc vượt quá ngữ cảnh của 2-3 câu đơn lẻ. | **0.84** (Rất tốt) |
| **3. Paragraph-based** | Phân cách: `\n\n`. Ngắt dựa trên dấu xuống dòng kép đặc trưng của đoạn văn. | Tài liệu có cấu trúc đoạn văn (Docs, Sách). Giữ trọn vẹn ý tưởng của một đoạn. | Khi đoạn văn quá dài vượt quá giới hạn token của Embedding model. | **0.70** (Trung bình khá) |
| **4. Sliding Window** | Window: 200 ký tự. Step: 150 ký tự. (Overlap 25%). Chunk sau chứa một phần của chunk trước. | Văn bản pháp luật (Legal), y tế cần bối cảnh liên tục giữa các phần. | Dataset lớn vì gây bùng nổ dữ liệu (Data redundancy) và chi phí lưu trữ cao. | **0.31** (Thấp - do lỗi ranh giới) |
| **5. Semantic chunking** | Ngưỡng (Threshold): 0.5 và 0.7. Dùng MiniLM-L6 tính tương đồng vector giữa các câu liên tiếp. | Forum, ghi chú, văn bản thay đổi chủ đề liên tục. Yêu cầu độ chính xác cao nhất. | Khi hệ thống hạn chế về tài nguyên tính toán (Compute) vì chi phí Embedding cao. | **0.89** (Cao nhất) |
| **6. Recursive chunking** | Size: 800 ký tự. Separators: `["\n\n", "\n", " ", ""]`. Ưu tiên ngắt từ mức lớn xuống mức nhỏ. | PDF, Report, tài liệu kỹ thuật có nhiều cấp bậc (Heading, List). | Văn bản thô (Raw text) không có định dạng rõ ràng, dễ bị phân nhỏ quá mức. | **0.77** (Khá tốt) |
| **7. Graph-based** | Thực thể (Entities) & Quan hệ (Relations). Dùng LLM trích xuất tri thức trước khi chia. | Dữ liệu quan hệ phức tạp (Y khoa, Phân tích dữ liệu kết nối). | Các dự án yêu cầu chi phí thấp và triển khai nhanh vì độ phức tạp xây dựng đồ thị cao. | *N/A (Cần thêm thực nghiệm)* |

### Source:

[1] [https://www.pinecone.io/learn/chunking-strategies/](https://www.pinecone.io/learn/chunking-strategies/)

[2] https://www.ibm.com/think/topics/agentic-chunking#:~:text=But%20due%20to%20the%20limitations,time%20while%20maintaining%20contextual%20understanding

[3] https://stackoverflow.blog/2024/12/27/breaking-up-is-hard-to-do-chunking-in-rag-applications/

[4] https://research.trychroma.com/evaluating-chunking

[5] [https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-chunking-phase#:~:text=You must choose the fixed,semantic information than character count](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-chunking-phase#:~:text=You%20must%20choose%20the%20fixed,semantic%20information%20than%20character%20counts)