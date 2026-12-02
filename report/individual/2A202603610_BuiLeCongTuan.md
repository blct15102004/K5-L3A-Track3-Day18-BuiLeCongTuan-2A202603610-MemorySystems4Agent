# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## 1. Thông tin và cách tái hiện

- Họ và tên: Bùi Lê Công Tuấn
- MSSV: `2A202603610`
- Repo bài nộp: `https://github.com/blct15102004/K5-L3A-Track3-Day18-BuiLeCongTuan-2A202603610-MemorySystems4Agent`
- Commit gốc khi bắt đầu làm bài: `fab9df1` (lưu ý: toàn bộ code, log và báo cáo sẽ được commit ở lần push nộp bài cuối cùng từ trạng thái này)
- Môi trường chạy thực tế: Windows (PowerShell), Python `3.11.6`, virtualenv `.venv`, cài dependency từ `lab/config/requirements.txt` (`python-dotenv==1.0.1`, `tabulate==0.9.0`, `pytest==8.4.2`).

Các lệnh mình dùng từ thư mục gốc của repo để cài đặt và kiểm tra lại toàn bộ kết quả:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt

python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
```

## 2. Thiết kế CP1–CP3

Mình tách bài làm thành ba lớp nhớ riêng đúng theo yêu cầu của đề, dùng chung một cách ước lượng token để so sánh công bằng giữa Baseline và Advanced.

### Ước lượng token và lưu hồ sơ (`lab/src/memory_store.py`)

Hàm `estimate_tokens(text)` strip khoảng trắng hai đầu, trả `0` nếu chuỗi rỗng, còn lại tính `max(1, (len(stripped) + 3) // 4)`. Công thức này đơn giản, chạy nhanh và luôn trả cùng một số nguyên với cùng chuỗi đầu vào ở cả hai agent.

Với lớp nhớ bền vững, `UserProfileStore` ánh xạ mỗi `user_id` tới đúng một file `<root_dir>/<user_id>/User.md`. Trong `path_for(user_id)`, mình kiểm tra `user_id` bằng regex chỉ cho phép ký tự an toàn (`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`), chặn rõ các chuỗi chứa `..`, `/`, `\`, `:` và kiểm tra lại bằng `is_relative_to(root_dir.resolve())` để tránh path traversal; nếu không hợp lệ thì ném `ValueError`. Các hàm `read_text`, `write_text` (ghi UTF-8 với `newline="\n"` để `file_size` khớp số byte trên Windows), `edit_text` (thay đúng lần xuất hiện đầu tiên, không thấy thì trả `False`) và `file_size` đều thao tác trực tiếp trên đĩa nên tạo lại instance mới vẫn đọc lại được bình thường.

Thay vì lưu nguyên đoạn chat vào `User.md`, mình lưu dạng Markdown có cấu trúc theo `PROFILE_FIELDS` thông qua hai helper `facts()` và `upsert_facts()`, ví dụ:

```markdown
# User Profile

- Tên: DũngCT Stress
- Nơi ở hiện tại: Đà Nẵng
- Nghề nghiệp hiện tại: MLOps engineer
- Style trả lời mong muốn: ngắn gọn theo 3 bullet có ví dụ thực chiến
- Mối quan tâm kỹ thuật: Python, AI ứng dụng, MLOps
```

Cách lưu này giữ file `User.md` nhỏ gọn, dễ mở ra đọc kiểm tra và quan trọng nhất là khi người dùng đính chính thì giá trị mới thay thế hẳn giá trị cũ thay vì để cả hai tồn tại song song.

### Trích xuất fact, xử lý đính chính và nhiễu

Trong `extract_profile_updates(message)`, mình dùng `normalize_text`, `split_sentences` và `find_known_locations` có sẵn trong `vi_text.py`. Mỗi câu đi qua bộ lọc câu hỏi và câu yêu cầu nhắc lại trước (`_is_question`), nhờ vậy câu hỏi như `"Mình có sống ở Đà Nẵng không?"` hay yêu cầu recall sẽ không bị biến thành fact.

Khi xử lý địa điểm (`_extract_location`), mình không lấy máy móc địa danh xuất hiện cuối cùng mà xét ngữ cảnh hai bên trong cùng mệnh đề: loại các địa danh đi kèm dấu hiệu phủ định/quá khứ/nhiễu (`không còn ở`, `lúc đầu`, `trước đó`, `chỉ là nơi`, `đi họp`, `ví dụ cũ`) và chỉ nhận khi có tín hiệu cư trú (`đang sống ở`, `chuyển sang sống ở`, `nơi ở hiện tại là`, mẫu `từ X sang Y`). Tương tự, `_extract_profession` tách mệnh đề theo dấu câu và từ nối (`chứ`, `nhưng`), bỏ qua các mệnh đề có `chỉ là câu đùa`, `không còn làm`, `đừng nói` và lọc bỏ các cụm như `"làm việc từ xa"` hay `"làm sạch benchmark data"`. Riêng với `response_style`, khi người dùng bổ sung thêm chi tiết định dạng như `"bullet ngắn"` hay `"so sánh trade-off"` mà không hề đổi ý về độ ngắn, `_merge_style` giữ lại ý `"ngắn gọn"` đã lưu trước đó thay vì ghi đè mất.

### Compact memory (`CompactMemoryManager` và `summarize_messages`)

`CompactMemoryManager` tách trạng thái theo từng `thread_id`. Mỗi khi gọi `append`, tổng token của `summary` hiện có cộng toàn bộ `messages` đang giữ được đo lại bằng `estimate_tokens`. Chỉ khi tổng vượt `threshold_tokens` và số tin nhắn đang giữ lớn hơn `keep_messages` thì compaction mới chạy và tăng `compactions` lên 1.

Một điểm mình thấy dễ sai ở phần nén là nếu chỉ giữ `max_items` dòng tóm tắt gần nhất thì sau 10–20 lượt dài, các thông tin ổn định xuất hiện từ lượt đầu (như tên người dùng) sẽ bị trôi mất. Vì vậy mình tách phần nén thành hai phần bên trong `summary`: phần `Facts:` tích lũy các fact ổn định trích được từ tin nhắn cũ (không bị đẩy ra theo cửa sổ trượt) và tối đa 6 dòng ghi chú ngắn gọn cho các lượt gần hơn (cắt gọn đầu câu và bỏ trùng lặp). Nhờ đó summary giữ được kích thước nhỏ ổn định qua nhiều lần compact mà không làm mất thông tin quan trọng từ đầu thread.

### Hai agent (`agent_baseline.py` và `agent_advanced.py`)

- `BaselineAgent` chỉ giữ lịch sử trong `self.sessions[thread_id]`, không đụng tới `User.md` (`memory_file_size` luôn bằng 0, `compaction_count` luôn bằng 0). Trong cùng thread, agent gom fact từ chính `session.messages` của thread đó để trả lời; sang thread mới thì `sessions` chưa có gì nên trả lời chưa có thông tin.
- `AdvancedAgent` đi đúng luồng: trích fact -> cập nhật `User.md` -> append tin nhắn user vào `CompactMemoryManager` -> đo prompt context (`User.md` + `summary` + `recent messages`, tin nhắn user hiện tại chỉ tính một lần) -> sinh câu trả lời từ hồ sơ bền vững -> append câu trả lời của assistant -> cộng dồn `thread_tokens` và `thread_prompt_tokens`. Để hai user khác nhau không bị lẫn lịch sử ngay cả khi dùng trùng tên thread, mình gắn khóa trong `compact_memory` theo dạng `f"{user_id}::{thread_id}"` trong hàm `_scoped_thread_id`.

## 3. Hai bảng benchmark CP4

Số liệu dưới đây lấy nguyên văn từ lần chạy thật `python lab/src/benchmark.py` lưu tại [lab/results/benchmark.txt](../../lab/results/benchmark.txt).

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3309 | 14898 | 0.00 | 1.50 | 0 | 0 |
| Advanced | 3251 | 22397 | 1.00 | 5.00 | 382 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2730 | 22318 | 0.00 | 1.50 | 0 | 0 |
| Advanced | 2726 | 8637 | 1.00 | 5.00 | 274 | 13 |

### Phép đo, công thức quality và kiểm tra lặp lại

- Chuẩn hóa recall (`recall_points`): chuẩn hóa cả câu trả lời và từng chuỗi trong `expected_contains` về Unicode NFC rồi `casefold()`. Khớp đủ toàn bộ chuỗi kỳ vọng được `1.0`, khớp một phần được `0.5`, không khớp hoặc danh sách kỳ vọng rỗng được `0.0`. Agent không bao giờ nhận `expected_contains`.
- Công thức `heuristic_quality` (thang `0.0–5.0`):
  - Độ phủ fact (`0.0–3.5`): `3.5 * (số chuỗi khớp / tổng số chuỗi kỳ vọng)`.
  - Độ dài & rõ ràng (`0.0–1.0`): `+0.5` nếu câu trả lời dài ít nhất 12 ký tự và `+0.5` nếu không vượt quá 400 ký tự.
  - Tính có căn cứ / trung thực (`0.0–0.5`): `+0.5` nếu có khớp fact và không né tránh, hoặc khi không có fact nào khớp mà câu trả lời thừa nhận thẳng là chưa có thông tin (giúp Baseline trung thực nhận 1.50 thay vì bị gộp chung với trả lời rỗng 0.00).
  - Lưu ý: đây chỉ là heuristic so khớp chuỗi cho chế độ offline, không đánh giá được độ tự nhiên hay lập luận ngữ nghĩa như LLM thật.
- Phạm vi đếm và cách cô lập state: trong `run_agent_benchmark`, mỗi conversation chạy trên một training thread riêng, ngay sau đó mỗi câu recall chạy trên một fresh thread riêng chưa có tin nhắn nào. Tất cả lượt training lẫn recall đều được cộng vào `Agent tokens only`, `Prompt tokens processed` và `Compactions`. Hàm `_run_suite` bọc mỗi suite trong `tempfile.TemporaryDirectory` kết hợp `dataclasses.replace(base_config, state_dir=...)`, nên `state/` mặc định không bị ghi đè và dữ liệu giữa hai suite không lẫn nhau.
- Mình chạy `python lab/src/benchmark.py` hai lần liên tiếp và kiểm tra từng con số ở cả hai bảng: kết quả trùng khớp hoàn toàn (3309 / 14898 / 3251 / 22397 ở Standard và 2730 / 22318 / 2726 / 8637 ở Stress).

## 4. Phân tích và test CP5

### Phân tích hành vi và đánh đổi

1. **Nhớ qua phiên mới và qua lần khởi tạo lại**: Baseline không có lớp nhớ ngoài RAM theo thread nên cả 14 câu recall ở Standard và 3 câu ở Stress đều trả về `0.00`. Advanced đọc trực tiếp từ `User.md` trên đĩa nên dù mở thread mới hay khởi tạo lại một instance `AdvancedAgent` hoàn toàn mới, chỉ cần trỏ cùng `state_dir` là vẫn trả lời đúng `1.00`.
2. **Vì sao ở Standard, Advanced lại tốn nhiều prompt token hơn Baseline?** Nhìn bảng Standard, `Prompt tokens processed` của Advanced là `22,397` trong khi Baseline chỉ `14,898` (nhiều hơn khoảng 50.3%). Nguyên nhân rất rõ: 10 conversation trong Standard đều ngắn (mỗi thread khoảng 10 lượt, tổng ngữ cảnh một thread chưa vượt ngưỡng `compact_threshold_tokens = 600` nên `Compactions = 0`). Trong khi đó, ở mọi lượt của cả 101 turn training lẫn 14 turn recall, Advanced đều phải nạp thêm nội dung `User.md` (~382 bytes) vào prompt. Đây là chi phí cố định thật của persistent memory khi hội thoại ngắn.
3. **Tác động của compact ở hội thoại dài (Stress)**: Sang Long-Context Stress, mỗi lượt rất dài khiến lịch sử tăng nhanh. Baseline giữ nguyên toàn bộ tin nhắn cũ nên lượng token phải xử lý tăng theo dạng bậc hai, lên tới `22,318` token chỉ sau 16 lượt + 3 lượt recall. Advanced kích hoạt compact `13` lần, giữ 4 tin nhắn gần nhất và nén phần cũ vào summary, kéo `Prompt tokens processed` xuống còn `8,637` token — giảm khoảng **61.3%** so với Baseline mà vẫn giữ recall `1.00`.
4. **Memory growth, rủi ro fact sai và giới hạn mô phỏng offline**:
   - File `User.md` tăng lên `382 bytes` ở Standard và `274 bytes` ở Stress. Trong thực tế nếu dùng lâu dài mà không có cơ chế gộp/dọn dẹp (memory decay hoặc prune), file hồ sơ sẽ lớn dần và kéo theo prompt token tăng theo ở mọi lượt.
   - Nếu bộ trích xuất nhận nhầm một câu nói đùa hay ngữ cảnh tạm thời làm fact thật, thông tin sai đó sẽ bám dai dẳng qua nhiều phiên sau vì được đọc lại mỗi lần trả lời.
   - Tương tự, compact nén các tin nhắn cũ thành ghi chú ngắn nên các chi tiết nhỏ (như con số cụ thể trong các bản tin của Stress test) chắc chắn bị rơi bớt; compact chỉ hợp để giảm chi phí ngữ cảnh chứ không thay thế được việc lưu trữ chi tiết nguyên văn.
   - Ngoài ra, cách chấm `recall_points` bằng kiểm tra chuỗi con có điểm yếu: nếu một agent trả lời liệt kê cả nơi ở cũ lẫn nơi ở mới (ví dụ vừa có Đà Nẵng vừa có Huế) thì vẫn được 1 điểm recall chuỗi dù câu trả lời sai về nghĩa. Vì vậy mình phải kiểm tra thêm bằng các assertion phủ định (`not in`) trong test để chắc chắn fact cũ đã bị thay thế hẳn.

### Test cá nhân và các lỗi thực tế đã phát hiện, sửa lại

Trong [lab/tests/student/test_agents.py](../../lab/tests/student/test_agents.py), ngoài 4 test cốt lõi (`test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread`), mình viết thêm 2 test ngoài dataset:
- `test_recall_prompt_without_question_mark_does_not_corrupt_profile`: kiểm tra câu yêu cầu nhắc lại không có dấu `?` không được ghi đè `User.md`.
- `test_correction_noise_and_same_thread_name_isolation`: kiểm tra hai user dùng chung tên thread `"shared-name"` trên cùng một instance `AdvancedAgent`, kèm đính chính nơi ở (`Cần Thơ -> Đà Lạt`), nhiễu đi họp (`Tokyo`) và câu đùa nghề nghiệp (`CTO`).

Bằng chứng chạy thật:
- Core autograder ([lab/results/pytest-core.txt](../../lab/results/pytest-core.txt)): `27 passed in 0.77s`.
- Student tests ([lab/results/pytest-student.txt](../../lab/results/pytest-student.txt)): `6 passed in 0.43s`.
- Toàn bộ suite (`python lab/tools/test_lab.py -q`): `53 passed in 1.86s`, `check_frozen.py` khớp `39/39`.

**Hai lỗi thực tế mình gặp trong quá trình làm và cách sửa:**
1. *Lỗi câu nhắc lại không có dấu `?` làm hỏng trường `Tên`*: khi chạy thử `AdvancedAgent` trên Stress dataset, câu recall thứ 3 (`"Nhắc lại giúp mình tên và style trả lời mình thích trong stress test này."`) không kết thúc bằng `?`, nên hàm `_is_question` bỏ qua; ngay sau đó regex `"mình tên ..."` khớp vào đoạn `"giúp mình tên và style..."` và ghi đè `Tên` trong `User.md` thành `"và style trả lời mình thích trong stress test này"`, làm câu recall này fail (2/3). Mình sửa bằng hai lớp: bổ sung các cụm yêu cầu nhắc lại (`nhắc lại giúp mình`, `nhắc lại style`, `tóm tắt ngắn về mình`, ...) vào `_QUESTION_PATTERNS`, đồng thời chặn `(?<!giúp\s)` và các từ nối đầu chuỗi ở `_NAME_PATTERNS` / `_NAME_TAIL_CUT_RE`. Chạy lại Stress recall đạt `3/3` và mình giữ lại thành một test hồi quy trong `test_agents.py`.
2. *Lỗi sót nghề nghiệp khi nối mệnh đề bằng `"và làm"`*: khi viết `test_cross_session_recall` với câu tự viết `"Mình đang sống ở Đà Nẵng và làm MLOps engineer."`, test lập tức báo fail ở Baseline vì `_PROFESSION_PATTERNS` ban đầu chỉ bắt `"mình/tôi/đang/vẫn làm"` mà quên trường hợp rút gọn chủ ngữ `"và làm ..."`. Sau khi thêm `và` vào nhóm tiền tố và giữ nguyên bộ lọc `_PROFESSION_INVALID_PREFIXES` (chặn `"làm việc"`, `"làm sạch"`, ...), cả `6/6` student test và `27/27` autograder test đều pass.

## 5. Bonus và tự đánh giá

Phần bonus (B1–B3: confidence threshold, memory decay, live mode): **không thực hiện** (0/10). Mình tập trung hoàn thiện sạch và kiểm chứng kỹ toàn bộ phần bắt buộc chạy offline.

Tự đánh giá theo rubric phần bắt buộc (100 điểm):

| Mã | Tiêu chí | Tự chấm | Ghi chú & bằng chứng |
|---|---|---:|---|
| C1 | Estimator dùng chung, ổn định | 5/5 | `estimate_tokens` trong `memory_store.py`, pass `cp1` |
| C2 | CRUD hồ sơ và đường dẫn user | 10/10 | `UserProfileStore` chặn traversal, cô lập user, edit 1 lần, pass `cp1` & student test |
| C3 | Compact có tác dụng | 15/15 | `CompactMemoryManager` giữ recent, bảo toàn fact đầu qua nhiều lần nén, giảm 61.3% prompt ở Stress |
| C4 | Baseline và counter | 10/10 | `BaselineAgent` nhớ cùng thread, quên thread mới, không tạo `User.md`, pass `cp2` |
| C5 | Persistent recall | 15/15 | `AdvancedAgent` nhớ qua instance mới, prompt gồm profile + summary + recent, pass `cp3` |
| C6 | Correction, nhiễu, tách user | 10/10 | Xử lý đúng đính chính, lọc câu hỏi/đi họp/câu đùa, tách user cả file lẫn thread |
| C7 | Định nghĩa chỉ số | 10/10 | Đủ 6 cột, recall NFC/casefold, công thức quality 0–5 rõ ràng |
| C8 | Giao thức benchmark | 10/10 | Fresh thread cho từng câu recall, state tạm sạch, lặp lại y hệt qua 2 lần chạy |
| C9 | Test cá nhân | 5/5 | Đủ 4 test cốt lõi + 2 test hồi quy/ngoài dataset, có assertion rõ ràng (`6 passed`) |
| C10 | Báo cáo và bằng chứng | 10/10 | Đủ bảng số liệu thật, log trong `lab/results/`, phân tích đánh đổi và lỗi thật |
| | **Tổng bắt buộc** | **100/100** | **Bonus: 0/10** |

Phần hạn chế còn lại: trích xuất fact hiện dựa trên luật và regex tiếng Việt nên với những câu diễn đạt quá gián tiếp hoặc ẩn ý sâu ngoài các mẫu thông thường vẫn có thể bỏ sót; đồng thời mô phỏng offline chưa kiểm chứng được hành vi thực tế của LLM khi sinh câu trả lời tự nhiên từ `User.md` và `summary`.

## 6. AI, tài liệu tham khảo và khó khăn

- Công cụ AI đã sử dụng: mình có dùng trợ lý AI (Antigravity) trong quá trình làm bài để cùng rà soát yêu cầu từ `docs/contracts.md`, thảo luận cấu trúc `CompactMemoryManager`, viết khung code/regex ban đầu cho các checkpoint và gợi ý thêm trường hợp kiểm thử biên. Sau mỗi bước mình đều tự đọc lại toàn bộ code, chạy trực tiếp từng nhóm test `cp1`–`cp5`, chạy thử trên cả hai file JSON để soi nội dung `User.md` sinh ra và tự tìm/sửa lỗi thực tế (như lỗi câu nhắc lại không có dấu `?` và lỗi câu nối `"và làm"`).
- Tài liệu tham khảo: các tài liệu trong repo đề bài gồm `README.md`, `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md` và module tiện ích `lab/src/vi_text.py`.
- Khó khăn gặp phải và điều tự rút ra: phần khó nhất không phải là đọc ghi file hay viết vòng lặp benchmark mà là xử lý các câu tiếng Việt tự nhiên vừa có đính chính vừa có nhiễu (như vừa nhắc thành phố cũ để phủ định, vừa nhắc thành phố mới, vừa nói đùa nghề khác). Nếu viết quá đơn giản thì dễ bị ghi đè sai vào `User.md`, còn viết quá chặt thì lại bỏ sót cách nói mới. Việc chạy thử trực tiếp trên dữ liệu và viết thêm test ngoài dataset giúp lộ lỗi sớm hơn nhiều so với chỉ nhìn autograder xanh.
