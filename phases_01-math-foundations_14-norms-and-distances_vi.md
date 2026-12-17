# Chuẩn và khoảng cách

> Hàm khoảng cách bạn chọn quyết định thế nào là “tương đồng”. Chọn sai, mọi bước sau đó đều sai theo.

**Loại bài:** Thực hành lập trình
**Ngôn ngữ:** Python, TypeScript
**Kiến thức cần có:** Giai đoạn 1, Bài 01 (Cách nhìn trực quan về đại số tuyến tính), Bài 02 (Vectơ, ma trận và các phép toán)
**Thời lượng:** ~90 phút

## Mục tiêu học tập

- Viết từ đầu các hàm tính khoảng cách L1, L2, cosin, Mahalanobis, Jaccard và khoảng cách chỉnh sửa
- Chọn thước đo khoảng cách phù hợp với một bài toán học máy cụ thể và giải thích vì sao các lựa chọn khác không phù hợp
- Liên hệ hai chuẩn L1 và L2 với các phương pháp chính quy hóa tương ứng là LASSO và Ridge, đồng thời mô tả hình dạng các miền ràng buộc của chúng
- Minh họa vì sao khi thay đổi thước đo, ta có thể tìm được những láng giềng gần nhất khác nhau trên cùng một tập dữ liệu

## Đặt vấn đề

Bạn có hai vectơ. Đó có thể là hai vectơ nhúng của từ, hai hồ sơ người dùng hoặc hai mảng điểm ảnh. Câu hỏi đặt ra là: chúng gần nhau đến mức nào?

Câu trả lời hoàn toàn phụ thuộc vào hàm khoảng cách bạn chọn. Hai điểm dữ liệu có thể là láng giềng gần nhất của nhau theo thước đo này nhưng lại cách xa nhau theo thước đo khác. Từ bộ phân loại KNN, hệ thống gợi ý, cơ sở dữ liệu vectơ đến thuật toán phân cụm và hàm mất mát, tất cả đều phụ thuộc vào lựa chọn này. Nếu chọn sai, mô hình sẽ tối ưu hóa sai mục tiêu.

Không có thước đo khoảng cách nào tốt nhất cho mọi bài toán. L2 phù hợp với dữ liệu không gian. Độ tương đồng cosin được dùng phổ biến nhất trong xử lý ngôn ngữ tự nhiên (NLP). Jaccard dùng cho tập hợp. Khoảng cách chỉnh sửa dùng cho chuỗi ký tự. Khoảng cách Mahalanobis tính đến mối tương quan giữa các đặc trưng. Khoảng cách Wasserstein xét việc dịch chuyển khối lượng xác suất. Mỗi thước đo đều dựa trên một giả định riêng về thế nào là “tương đồng”.

Trong bài học này, bạn sẽ tự xây dựng các hàm khoảng cách thông dụng từ đầu, tìm hiểu khi nào nên dùng từng hàm và thấy rằng chỉ cần đổi thước đo, bạn có thể tìm được những láng giềng gần nhất hoàn toàn khác nhau trên cùng một tập dữ liệu.

## Các khái niệm cơ bản

### Chuẩn: đo độ lớn của vectơ

Chuẩn đo “kích thước” của một vectơ. Mọi hàm khoảng cách giữa hai vectơ đều có thể viết dưới dạng chuẩn của hiệu hai vectơ đó: $d(a, b) = \lVert a - b \rVert$. Vì vậy, hiểu về chuẩn cũng là hiểu về khoảng cách.

### Chuẩn L1 (khoảng cách Manhattan)

Chuẩn L1 bằng tổng các giá trị tuyệt đối của các thành phần trong vectơ.

```math
\lVert x \rVert_1 = |x_1| + |x_2| + \cdots + |x_n|
```

Tên gọi “khoảng cách Manhattan” bắt nguồn từ cách tính quãng đường đi bộ trong một thành phố có mạng lưới đường phố dạng ô bàn cờ. Bạn chỉ có thể đi theo các trục ngang và dọc, không thể đi chéo.

```
Điểm A = (1, 1)
Điểm B = (4, 5)

Khoảng cách L1 = |4-1| + |5-1| = 3 + 4 = 7

Trên lưới này, bạn đi 3 ô phố về phía đông và 4 ô phố về phía bắc.
```

Khi nào nên dùng L1:
- Khi dữ liệu thưa và có nhiều chiều (đặc trưng văn bản, mã hóa one-hot)
- Khi muốn hạn chế ảnh hưởng của các giá trị ngoại lai (một chênh lệch rất lớn ở riêng một chiều không chi phối kết quả)
- Trong các bài toán lựa chọn đặc trưng (chính quy hóa L1 khuyến khích nghiệm thưa)

Liên hệ với chính quy hóa L1 (Lasso): khi cộng $\lVert w \rVert_1$ vào hàm mất mát, ta áp dụng mức phạt bằng tổng các giá trị tuyệt đối của các trọng số. Mức phạt này đưa các trọng số nhỏ về đúng 0, qua đó tự động lựa chọn đặc trưng. Trong không gian trọng số, số hạng phạt L1 tạo ra miền ràng buộc hình thoi. Các đỉnh của hình thoi nằm trên các trục tọa độ, nơi một số trọng số bằng 0.

Liên hệ với hàm mất mát: sai số tuyệt đối trung bình (MAE) là giá trị trung bình của các khoảng cách L1 giữa giá trị dự đoán và giá trị đích. Vì mức phạt tăng tuyến tính theo độ lớn của sai số, MAE ít nhạy cảm với các giá trị ngoại lai hơn MSE.

### Chuẩn L2 (khoảng cách Euclid)

Chuẩn L2 đo khoảng cách theo đường thẳng. Giá trị của chuẩn này bằng căn bậc hai của tổng bình phương các thành phần của vectơ.

```math
\lVert x \rVert_2 = \sqrt{x_1^2 + x_2^2 + \cdots + x_n^2}
```

Đây chính là định lý Pythagore quen thuộc trong hình học, mở rộng ra không gian $n$ chiều.

```
Điểm A = (1, 1)
Điểm B = (4, 5)

Khoảng cách L2 = sqrt((4-1)^2 + (5-1)^2) = sqrt(9 + 16) = sqrt(25) = 5.0

Đoạn thẳng nối hai điểm đi chéo qua lưới.
```

Khi nào nên dùng L2:
- Khi dữ liệu liên tục và có số chiều từ thấp đến trung bình
- Khi các đặc trưng có thang đo tương đương nhau
- Khi đo khoảng cách vật lý (dữ liệu không gian, số đo từ cảm biến)
- Khi so sánh độ tương đồng giữa các ảnh ở cấp độ điểm ảnh

Liên hệ với chính quy hóa L2 (Ridge): cộng $\lVert w \rVert_2^2$ vào hàm mất mát là cách phạt các trọng số lớn. Khác với L1, L2 không đưa trọng số về đúng 0 mà thu nhỏ tất cả các trọng số theo tỷ lệ, khiến chúng tiến gần về 0. Số hạng phạt L2 tạo ra miền ràng buộc hình tròn nên không có đỉnh nhọn trên các trục tọa độ. Các trọng số trở nên nhỏ nhưng hiếm khi bằng đúng 0.

Liên hệ với hàm mất mát: để tính sai số bình phương trung bình (MSE), ta bình phương từng khoảng cách L2 rồi lấy trung bình. Phép bình phương khiến sai số lớn bị phạt nặng hơn nhiều so với sai số nhỏ.

```math
\begin{aligned}
\text{MAE (L1 loss):} \quad & |y - \hat{y}| && \text{Linear penalty. Robust to outliers.} \\
\text{MSE (L2 loss):} \quad & (y - \hat{y})^2 && \text{Quadratic penalty. Sensitive to outliers.}
\end{aligned}
```

### Chuẩn Lp: họ chuẩn tổng quát

L1 và L2 là hai trường hợp đặc biệt của chuẩn Lp:

```math
\lVert x \rVert_p = (|x_1|^p + |x_2|^p + \cdots + |x_n|^p)^{1/p}
```

Hình dạng của “quả cầu đơn vị” thay đổi theo giá trị của $p$ (quả cầu đơn vị là tập hợp tất cả các điểm cách gốc tọa độ không quá 1 đơn vị; các hình dưới đây mô tả biên của tập hợp này):

```
p=1:    Hình thoi                      (các đỉnh nằm trên các trục tọa độ)
p=2:    Đường tròn/mặt cầu             (dạng tròn quen thuộc)
p=3:    Siêu elip                      (hình vuông bo tròn các góc)
p=inf:  Hình vuông/siêu lập phương     (các cạnh song song với các trục tọa độ)
```

### Chuẩn L∞ (khoảng cách Chebyshev)

Khi $p$ tiến tới vô cùng, chuẩn Lp hội tụ về giá trị tuyệt đối lớn nhất trong các thành phần của vectơ.

```math
\lVert x \rVert_\infty = \max(|x_1|, |x_2|, \ldots, |x_n|)
```

Khoảng cách giữa hai điểm chỉ phụ thuộc vào chiều mà tọa độ của chúng chênh lệch nhiều nhất. Các chiều còn lại không ảnh hưởng đến kết quả.

```math
\begin{aligned}
\text{Point } A &= (1, 1) \\
\text{Point } B &= (4, 5) \\[6pt]
L_\infty \text{ distance} &= \max(|4-1|, |5-1|) = \max(3, 4) = 4
\end{aligned}
```

Khi nào nên dùng L∞:
- Khi cần quan tâm đến chiều có độ lệch lớn nhất
- Khi tính số bước đi trên bàn cờ (quân vua trong cờ vua di chuyển theo khoảng cách L∞: đi một ô theo hướng nào cũng chỉ tốn 1 nước)
- Khi kiểm tra dung sai trong sản xuất (mọi kích thước đều phải nằm trong giới hạn cho phép)

### Độ tương đồng cosin và khoảng cách cosin

Độ tương đồng cosin chỉ xét góc giữa hai vectơ mà không xét độ lớn của chúng.

```math
\text{cos\_sim}(a, b) = \frac{a \cdot b}{\lVert a \rVert_2 \, \lVert b \rVert_2}
```

Giá trị này nằm trong khoảng từ -1 (ngược hướng) đến +1 (cùng hướng). Hai vectơ vuông góc có độ tương đồng cosin bằng 0.

Ta chuyển độ tương đồng cosin thành khoảng cách cosin theo công thức: cosine_distance = 1 - cosine_similarity. Khoảng cách này nhận giá trị từ 0 (cùng hướng) đến 2 (ngược hướng).

```math
\begin{aligned}
& a = (1, 0) \qquad b = (1, 1) \\[6pt]
& \text{cos\_sim} = \frac{1 \cdot 1 + 0 \cdot 1}{1 \cdot \sqrt{2}} = \frac{1}{\sqrt{2}} = 0.707 \\
& \text{cos\_dist} = 1 - 0.707 = 0.293
\end{aligned}
```

Vì sao độ tương đồng cosin được dùng phổ biến nhất trong NLP và khi so sánh các vectơ nhúng? Khi so sánh văn bản, độ dài tài liệu không nên ảnh hưởng đến độ tương đồng. Hai tài liệu cùng nói về mèo vẫn nên được coi là “tương đồng” dù tài liệu này dài gấp đôi tài liệu kia. Độ tương đồng cosin bỏ qua độ lớn (độ dài) của vectơ và chỉ xét hướng. Hai tài liệu có cùng phân bố tần suất từ nhưng khác độ dài sẽ có hai vectơ biểu diễn cùng hướng, nên độ tương đồng cosin bằng 1.0.

Khi nào nên dùng độ tương đồng cosin:
- Khi so sánh văn bản (vectơ TF-IDF, vectơ nhúng biểu diễn từ hoặc câu)
- Trong mọi lĩnh vực mà độ lớn là nhiễu còn hướng mang thông tin hữu ích
- Trong các hệ thống gợi ý (vectơ biểu diễn sở thích của người dùng)
- Khi tìm kiếm theo vectơ nhúng (các cơ sở dữ liệu vectơ hầu như luôn dùng độ tương đồng cosin hoặc tích vô hướng)

### So sánh độ tương đồng theo tích vô hướng và độ tương đồng cosin

Tích vô hướng của hai vectơ được tính như sau:

```math
\begin{aligned}
a \cdot b &= a_1 b_1 + a_2 b_2 + \cdots + a_n b_n \\
&= \lVert a \rVert \, \lVert b \rVert \cos(\text{angle})
\end{aligned}
```

Độ tương đồng cosin là tích vô hướng đã được chuẩn hóa bằng cách chia cho tích độ dài của hai vectơ. Khi cả hai vectơ đã được chuẩn hóa về độ dài đơn vị (độ lớn = 1), tích vô hướng và độ tương đồng cosin có cùng giá trị.

```math
\text{If } \lVert a \rVert = 1 \text{ and } \lVert b \rVert = 1: \quad a \cdot b = \cos(\text{angle between } a \text{ and } b)
```

Khi nào hai thước đo này cho kết quả khác nhau? Tích vô hướng tính đến cả độ lớn của vectơ. Vectơ dài hơn sẽ có điểm số tính theo tích vô hướng cao hơn. Điều này hữu ích trong một số hệ thống truy xuất thông tin khi bạn muốn các mục “phổ biến” được xếp hạng cao hơn. Khi đó, độ lớn của vectơ là dấu hiệu ngầm cho biết chất lượng hoặc tầm quan trọng của từng mục.

```
a = (3, 0)    b = (1, 0)    c = (0, 1)

dot(a, b) = 3     dot(a, c) = 0
cos(a, b) = 1.0   cos(a, c) = 0.0

Cả hai cách đều cho cùng kết luận về hướng, nhưng tích vô hướng còn phản ánh độ lớn.
```

Trong thực tế:
- Dùng độ tương đồng cosin khi chỉ muốn so sánh hướng của các vectơ
- Dùng tích vô hướng khi độ lớn của vectơ mang thông tin hữu ích
- Nhiều cơ sở dữ liệu vectơ (Pinecone, Weaviate, Qdrant) cho phép bạn chọn một trong hai cách
- Nếu các vectơ nhúng đã được chuẩn hóa theo chuẩn L2 thì chọn cách nào cũng cho cùng kết quả

### Khoảng cách Mahalanobis

Khoảng cách Euclid coi mọi chiều là như nhau. Tuy nhiên, nếu các đặc trưng có tương quan với nhau hoặc có thang đo khác nhau, L2 sẽ cho kết quả dễ gây hiểu lầm.

Khoảng cách Mahalanobis tính đến cấu trúc hiệp phương sai của dữ liệu.

```math
d_M(x, y) = \sqrt{(x - y)^T S^{-1} (x - y)}
```

Trong đó, $S$ là ma trận hiệp phương sai của dữ liệu.

Có thể hình dung cách tính khoảng cách Mahalanobis như sau: trước hết, ta khử tương quan và chuẩn hóa dữ liệu (gọi là phép làm trắng), sau đó tính khoảng cách L2 trong không gian đã biến đổi. Nếu $S$ là ma trận đơn vị (các đặc trưng không tương quan với nhau và đều có phương sai bằng 1), khoảng cách Mahalanobis chính là khoảng cách Euclid.

```
Ví dụ: chiều cao và cân nặng có tương quan với nhau.
Một người cao 6'2" và nặng 180 lbs thì không có gì bất thường.
Một người cao 5'0" và nặng 180 lbs lại là trường hợp bất thường.

Theo khoảng cách Euclid, cả hai người có thể cách điểm trung bình một khoảng như nhau.
Khoảng cách Mahalanobis xác định đúng người thứ hai là một trường hợp ngoại lai
vì có xét đến mối tương quan giữa chiều cao và cân nặng.
```

Khi nào nên dùng khoảng cách Mahalanobis:
- Khi phát hiện điểm ngoại lai (những điểm ở xa điểm trung bình theo khoảng cách Mahalanobis được xem là điểm ngoại lai)
- Khi phân loại dữ liệu có các đặc trưng khác nhau về thang đo và mức độ tương quan
- Khi có đủ dữ liệu để ước lượng ma trận hiệp phương sai một cách đáng tin cậy
- Khi kiểm soát chất lượng trong sản xuất (giám sát quy trình đa biến)

### Độ tương đồng Jaccard (dùng cho tập hợp)

Độ tương đồng Jaccard đo mức độ trùng nhau giữa hai tập hợp.

```math
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
```

Giá trị này nằm trong khoảng từ 0 (không có phần tử chung) đến 1 (hai tập hợp giống hệt nhau). Khoảng cách Jaccard = 1 - độ tương đồng Jaccard.

```
A = {cat, dog, fish}
B = {cat, bird, fish, snake}

Giao = {cat, fish}                     Số phần tử = 2
Hợp  = {cat, dog, fish, bird, snake}   Số phần tử = 5

Độ tương đồng Jaccard = 2/5 = 0.4
Khoảng cách Jaccard = 0.6
```

Khi nào nên dùng Jaccard:
- Khi so sánh các tập hợp thẻ, danh mục hoặc đặc trưng
- Khi đánh giá độ tương đồng giữa các tài liệu dựa trên việc một từ có xuất hiện hay không (không xét tần suất)
- Khi phát hiện các bản gần trùng lặp (dùng MinHash để tính xấp xỉ độ tương đồng Jaccard)
- Khi so sánh các vectơ đặc trưng nhị phân (dữ liệu biểu thị sự có mặt hoặc vắng mặt)
- Khi đánh giá các mô hình phân đoạn (tỷ số giữa phần giao và phần hợp, tức IoU, chính là chỉ số Jaccard)

### Khoảng cách chỉnh sửa (khoảng cách Levenshtein)

Khoảng cách chỉnh sửa là số thao tác tối thiểu cần thực hiện để biến chuỗi này thành chuỗi khác. Mỗi thao tác chỉ tác động đến một ký tự: chèn, xóa hoặc thay thế.

```
"kitten" -> "sitting"

kitten -> sitten  (thay k -> s)
sitten -> sittin  (thay e -> i)
sittin -> sitting (chèn g)

Khoảng cách chỉnh sửa = 3
```

Ta dùng quy hoạch động để tính khoảng cách này. Lần lượt điền vào ma trận sao cho phần tử ở vị trí $(i, j)$ là khoảng cách chỉnh sửa giữa $i$ ký tự đầu tiên của chuỗi A và $j$ ký tự đầu tiên của chuỗi B.

```
        ""  s  i  t  t  i  n  g
    ""   0  1  2  3  4  5  6  7
    k    1  1  2  3  4  5  6  7
    i    2  2  1  2  3  4  5  6
    t    3  3  2  1  2  3  4  5
    t    4  4  3  2  1  2  3  4
    e    5  5  4  3  2  2  3  4
    n    6  6  5  4  3  3  2  3
```

Khi nào nên dùng khoảng cách chỉnh sửa:
- Kiểm tra và sửa lỗi chính tả
- Căn chỉnh trình tự DNA (với các thao tác có trọng số)
- So khớp chuỗi gần đúng
- Loại bỏ các bản ghi trùng lặp trong dữ liệu văn bản chưa được làm sạch

### Độ phân kỳ KL (không phải khoảng cách nhưng thường được dùng như một khoảng cách)

Độ phân kỳ KL đo mức độ khác biệt giữa hai phân phối xác suất. Dù Bài 09 đã đề cập đến khái niệm này, ta vẫn cần nhắc lại ở đây vì nhiều người dùng độ phân kỳ KL như một “khoảng cách”.

```math
D_{KL}(P \,\|\, Q) = \sum_x p(x) \log\frac{p(x)}{q(x)}
```

Tính chất quan trọng: độ phân kỳ KL KHÔNG đối xứng.

```math
D_{KL}(P \,\|\, Q) \ne D_{KL}(Q \,\|\, P)
```

Như vậy, độ phân kỳ KL không đáp ứng một yêu cầu cơ bản của mêtric. Nó cũng không thỏa mãn bất đẳng thức tam giác. Đây là độ phân kỳ chứ không phải khoảng cách.

KL thuận $(D_{KL}(P \Vert Q))$ có xu hướng “tìm về giá trị trung bình”: $Q$ cố gắng bao phủ tất cả các đỉnh của $P$.
KL ngược $(D_{KL}(Q \Vert P))$ có xu hướng “tìm đến một đỉnh”: $Q$ chỉ tập trung vào một đỉnh của $P$.

Độ phân kỳ KL thường xuất hiện trong:
- Bộ tự mã hóa biến phân (VAE), trong đó số hạng KL của ELBO kéo phân phối tiềm ẩn về gần phân phối tiên nghiệm
- Chưng cất tri thức (mô hình học sinh cố gắng tái tạo phân phối của mô hình giáo viên)
- RLHF (số hạng phạt KL giúp mô hình sau khi tinh chỉnh không khác quá xa mô hình gốc)
- Các phương pháp gradient chính sách (giới hạn mức thay đổi của chính sách sau mỗi lần cập nhật)

### Khoảng cách Wasserstein (khoảng cách vận chuyển đất)

Khoảng cách Wasserstein đo lượng “công” tối thiểu cần thực hiện để biến một phân phối xác suất thành một phân phối khác. Hãy hình dung một phân phối là một đống đất, còn phân phối kia là một cái hố. Để lấp hố, bạn cần chuyển bao nhiêu đất và chuyển đi bao xa?

```math
W(P, Q) = \inf_{\gamma} \mathbb{E}[d(x, y)] \quad \text{(over all transport plans } \gamma\text{)}
```

Với các phân phối một chiều, công thức rút gọn thành tích phân của độ chênh lệch tuyệt đối giữa hai hàm phân phối tích lũy (CDF):

```math
W_1(P, Q) = \int |\text{CDF}_P(x) - \text{CDF}_Q(x)| \, dx
```

Vì sao khoảng cách Wasserstein quan trọng:
- Đây là một mêtric đúng nghĩa (có tính đối xứng và thỏa mãn bất đẳng thức tam giác)
- Ngay cả khi hai phân phối không chồng lấp, ta vẫn tính được gradient (trong khi độ phân kỳ KL tiến tới vô cùng)
- Nhờ tính chất này, khoảng cách Wasserstein đóng vai trò cốt lõi trong các mô hình Wasserstein GAN (WGAN), giúp khắc phục tình trạng huấn luyện không ổn định ở các mô hình GAN ban đầu

```
Hai phân phối không chồng lấp:

P: [1, 0, 0, 0, 0]    Q: [0, 0, 0, 0, 1]

Độ phân kỳ KL: vô cùng (logarit của 0)
Wasserstein: 4 (dịch chuyển toàn bộ khối lượng xác suất đi 4 ô)

Khoảng cách Wasserstein cho gradient có ý nghĩa, còn độ phân kỳ KL thì không.
```

Khi nào nên dùng khoảng cách Wasserstein:
- Khi huấn luyện GAN (WGAN, WGAN-GP)
- Khi so sánh các phân phối có thể không chồng lấp nhau
- Trong các bài toán vận chuyển tối ưu
- Khi truy xuất ảnh (so sánh biểu đồ tần suất màu)

### Vì sao các bài toán khác nhau cần những thước đo khoảng cách khác nhau?

| Bài toán | Thước đo phù hợp nhất | Lý do |
|------|--------------|-----|
| Đánh giá độ tương đồng giữa các văn bản | Cosin | Độ lớn là nhiễu, còn hướng biểu thị ý nghĩa |
| So sánh ảnh theo từng điểm ảnh | L2 | Quan hệ không gian rất quan trọng và các đặc trưng có thang đo tương đương nhau |
| Vectơ đặc trưng thưa, nhiều chiều | L1 | Ít bị ảnh hưởng bởi các giá trị ngoại lai, không khuếch đại những chênh lệch lớn hiếm gặp |
| Đo mức độ trùng nhau giữa các tập hợp (thẻ, danh mục) | Jaccard | Dữ liệu vốn có dạng tập hợp chứ không phải vectơ |
| So khớp chuỗi | Khoảng cách chỉnh sửa | Các thao tác tương ứng với cách con người chỉnh sửa văn bản |
| Phát hiện điểm ngoại lai | Mahalanobis | Tính đến thang đo của từng đặc trưng và mối tương quan giữa các đặc trưng |
| So sánh các phân phối | Độ phân kỳ KL | Đo lượng thông tin bị mất khi dùng $Q$ thay cho $P$ |
| Huấn luyện GAN | Wasserstein | Vẫn cho gradient ngay cả khi các phân phối không chồng lấp |
| Vectơ nhúng (cơ sở dữ liệu vectơ) | Cosin hoặc tích vô hướng | Mô hình nhúng được huấn luyện để mã hóa ngữ nghĩa vào hướng của vectơ |
| Gợi ý | Tích vô hướng | Độ lớn của vectơ có thể biểu thị mức độ phổ biến hoặc độ tin cậy |
| Trình tự DNA | Khoảng cách chỉnh sửa có trọng số | Chi phí thay thế phụ thuộc vào từng cặp nucleotide |
| Kiểm soát chất lượng trong sản xuất | L∞ | Cần xét kích thước có độ lệch lớn nhất |

### Liên hệ với hàm mất mát

Hàm mất mát là hàm khoảng cách dùng để so sánh giá trị dự đoán với giá trị đích.

```
Hàm mất mát                 Khoảng cách sử dụng          Đặc điểm
MSE                         Bình phương L2               Phạt nặng các sai số lớn
MAE                         L1                           Phạt như nhau cho mỗi đơn vị sai số
Huber                       L1 cho sai số lớn,           Kết hợp hai ưu điểm: ít nhạy với giá trị ngoại lai,
                            L2 cho sai số nhỏ            gradient trơn ở gần 0
Entropy chéo                Độ phân kỳ KL                Đo độ chênh lệch giữa các phân phối
Bản lề (Hinge)              max(0, margin - d)           Chỉ phạt khi d nhỏ hơn biên
Bộ ba (Triplet)             L2 (thường dùng)             Kéo mẫu dương lại gần,
                                                         đẩy mẫu âm ra xa
Tương phản (Contrastive)    L2                           Đưa các mẫu tương đồng lại gần nhau,
                                                         đẩy các mẫu khác nhau ra ngoài biên
```

### Liên hệ với chính quy hóa

Chính quy hóa bổ sung vào hàm mất mát một số hạng phạt dựa trên chuẩn của vectơ trọng số.

```
Chính quy hóa L1 (Lasso):     loss + lambda * ||w||_1
  -> Vectơ trọng số thưa. Một số trọng số bằng đúng 0.
  -> Tự động lựa chọn đặc trưng.
  -> Nghiệm có điểm gấp khúc (không khả vi tại 0).

Chính quy hóa L2 (Ridge):     loss + lambda * ||w||_2^2
  -> Các trọng số đều được thu nhỏ, tiến dần về 0.
  -> Không lựa chọn đặc trưng (không có trọng số nào bằng đúng 0).
  -> Nghiệm trơn tại mọi điểm.

Elastic Net:                  loss + lambda_1 * ||w||_1 + lambda_2 * ||w||_2^2
  -> Kết hợp tính thưa của L1 với tính ổn định của L2.
  -> Các đặc trưng có tương quan được giữ lại hoặc loại bỏ theo nhóm.
```

Vì sao L1 tạo ra nghiệm thưa còn L2 thì không? Hãy hình dung miền ràng buộc trong không gian trọng số hai chiều. Với L1, miền này là hình thoi, còn với L2, đó là hình tròn. Các đường đồng mức của hàm mất mát (các đường elip) thường chạm vào hình thoi tại một đỉnh, nơi một trọng số bằng 0. Với hình tròn, các đường này tiếp xúc tại một điểm trơn, nơi cả hai trọng số đều khác 0.

### Tìm kiếm láng giềng gần nhất

Mỗi hàm khoảng cách đều đặt ra một bài toán tìm kiếm láng giềng gần nhất: cho trước một điểm truy vấn, hãy tìm các điểm gần nó nhất trong tập dữ liệu.

Tìm kiếm chính xác láng giềng gần nhất có độ phức tạp $O(n \cdot d)$ cho mỗi truy vấn trên tập dữ liệu gồm $n$ điểm trong không gian $d$ chiều. Với các tập dữ liệu lớn, cách này quá chậm.

Các thuật toán tìm kiếm xấp xỉ láng giềng gần nhất (ANN) đánh đổi một phần nhỏ độ chính xác để tăng đáng kể tốc độ tìm kiếm:

```
Thuật toán             Cách tiếp cận                            Nơi sử dụng
Cây KD                 Phân hoạch không gian theo các trục      scikit-learn (số chiều thấp)
Cây hình cầu           Các siêu cầu lồng nhau                   scikit-learn (số chiều trung bình)
LSH                    Băm bằng các phép chiếu ngẫu nhiên       Phát hiện các bản gần trùng lặp
HNSW                   Đồ thị thế giới nhỏ phân cấp             FAISS, Qdrant, Weaviate
                       có thể điều hướng
IVF                    Chỉ mục tệp đảo kết hợp với              FAISS (quy mô hàng tỷ vectơ)
                       tìm kiếm theo cụm
Lượng tử hóa tích      Nén vectơ rồi tìm kiếm                   FAISS (khi bộ nhớ hạn chế)
                       trong không gian đã nén
```

HNSW (Hierarchical Navigable Small World) là thuật toán được dùng phổ biến nhất trong các cơ sở dữ liệu vectơ hiện đại. Thuật toán này xây dựng một đồ thị nhiều tầng, trong đó mỗi nút kết nối với các láng giềng gần nhất được xác định bằng phương pháp xấp xỉ. Quá trình tìm kiếm bắt đầu ở tầng trên cùng (các nút phân bố thưa, bước nhảy dài) rồi đi dần xuống tầng dưới cùng (các nút phân bố dày, bước nhảy ngắn).

```figure
norm-unit-balls
```

## Tự triển khai

### Bước 1: Viết các hàm tính chuẩn và khoảng cách

Bạn có thể xem mã nguồn đầy đủ trong `code/distances.py`. Tất cả các hàm đều được viết từ đầu, chỉ dùng các phép toán cơ bản của Python. Tệp `code/distances.ts` là bản chuyển sang TypeScript với đầy đủ các hàm và ví dụ minh họa tương ứng.

### Bước 2: Cùng một tập dữ liệu, khác thước đo, khác láng giềng

Ví dụ trong `distances.py` tạo một tập dữ liệu, chọn một điểm truy vấn rồi minh họa cách láng giềng gần nhất thay đổi theo thước đo khoảng cách. Điểm “gần nhất” theo L1 có thể không phải là điểm gần nhất theo L2 hoặc khoảng cách cosin.

### Bước 3: Tìm kiếm theo độ tương đồng giữa các vectơ nhúng

Đoạn mã mô phỏng cách tìm các “tài liệu” giống với truy vấn nhất bằng cách so sánh các vectơ nhúng. Kết quả cho thấy thứ tự xếp hạng có thể thay đổi khi dùng khoảng cách L2 thay cho độ tương đồng cosin.

## Ứng dụng

Ứng dụng phổ biến nhất trong thực tế là tìm các mục tương tự nhau trong cơ sở dữ liệu vectơ.

```python
import numpy as np

def cosine_similarity_matrix(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    X_normalized = X / norms
    return X_normalized @ X_normalized.T

embeddings = np.random.randn(1000, 768)

sim_matrix = cosine_similarity_matrix(embeddings)

query_idx = 0
similarities = sim_matrix[query_idx]
top_k = np.argsort(similarities)[::-1][1:6]
print(f"Top 5 most similar to item 0: {top_k}")
print(f"Similarities: {similarities[top_k]}")
```

Đó là cách hệ thống hoạt động khi bạn gọi `model.encode(text)` rồi tìm kiếm trong cơ sở dữ liệu vectơ. Mô hình nhúng ánh xạ văn bản thành vectơ. Cơ sở dữ liệu vectơ tính độ tương đồng cosin (hoặc tích vô hướng) giữa vectơ truy vấn và các vectơ đã lưu, đồng thời dùng các thuật toán ANN để không phải kiểm tra lần lượt tất cả các vectơ.

## Bài tập

1. Tính các khoảng cách L1, L2 và L∞ giữa hai điểm (1, 2, 3) và (4, 0, 6). Kiểm tra rằng $L_\infty \le L_2 \le L_1$ luôn đúng với mọi cặp điểm. Hãy chứng minh vì sao ba khoảng cách luôn có thứ tự này.

2. Tạo hai vectơ có độ tương đồng cosin cao (> 0.9) nhưng khoảng cách L2 lớn (> 10). Giải thích hiện tượng này về mặt hình học. Sau đó, tạo hai vectơ có độ tương đồng cosin thấp (< 0.3) nhưng khoảng cách L2 nhỏ (< 0.5).

3. Viết một hàm nhận vào một tập dữ liệu và một điểm truy vấn, rồi trả về láng giềng gần nhất theo từng thước đo khoảng cách: L1, L2, cosin và Mahalanobis. Tìm một tập dữ liệu sao cho bốn thước đo chọn ra bốn điểm gần nhất khác nhau.

4. Dựa vào hàm phân phối tích lũy (CDF), hãy tính bằng tay khoảng cách Wasserstein giữa [0.5, 0.5, 0, 0] và [0, 0, 0.5, 0.5]. Sau đó, tính khoảng cách này giữa [0.25, 0.25, 0.25, 0.25] và [0, 0, 0.5, 0.5]. Kết quả nào lớn hơn và vì sao?

5. Triển khai thuật toán MinHash để ước lượng độ tương đồng Jaccard. Tạo ngẫu nhiên 100 tập hợp, tính chính xác độ tương đồng Jaccard cho mọi cặp tập hợp rồi so sánh với kết quả xấp xỉ của MinHash khi lần lượt dùng 50, 100 và 200 hàm băm. Vẽ đồ thị sai số xấp xỉ.

### Gợi ý

**Bài tập 1.** Vectơ hiệu là (-3, 2, -3). Hãy dùng `l1_norm`, `l2_norm` và `linf_norm` để tính ba chuẩn của vectơ này. Khi chứng minh, hãy so sánh giá trị lớn nhất của $\lvert d_i \rvert$ với tổng bình phương các thành phần, rồi so sánh tổng bình phương đó với bình phương của tổng các giá trị tuyệt đối.

**Bài tập 2.** Độ tương đồng cosin không phụ thuộc vào độ dài, nên hãy bắt đầu với hai vectơ gần như cùng hướng rồi kéo dài một vectơ sao cho nó dài hơn hẳn vectơ kia. Trong trường hợp thứ hai, hãy chọn hai vectơ ngắn, gần gốc tọa độ và khác hướng, sau đó kiểm tra cả hai điều kiện bằng `cosine_similarity` và `l2_distance`.

**Bài tập 3.** Gọi `find_nearest_neighbor(query, dataset, distance_fn)` lần lượt với từng hàm `l1_distance`, `l2_distance`, `cosine_distance` và `mahalanobis_distance`. Hàm `demo_different_neighbors` minh họa một tập dữ liệu mà các thước đo cho kết quả khác nhau. Hãy đọc hàm này trước, rồi thay đổi các điểm cho đến khi cả bốn kết quả đều khác nhau.

**Bài tập 4.** Viết dãy tổng tích lũy của từng phân phối, sau đó cộng các độ chênh lệch tuyệt đối giữa hai dãy tại từng vị trí. Dùng `wasserstein_1d(p, q)` để kiểm tra cả hai kết quả tính tay, rồi dựa vào quãng đường mà khối lượng xác suất phải dịch chuyển để giải thích vì sao một kết quả lớn hơn kết quả kia.

**Bài tập 5.** Mỗi hàm băm cho một thành phần của chữ ký MinHash: đó là giá trị băm nhỏ nhất trong số các phần tử của tập hợp. Tỷ lệ các hàm băm cho cùng giá trị nhỏ nhất trên hai tập hợp là ước lượng độ tương đồng Jaccard của chúng. So sánh từng ước lượng với kết quả của `jaccard_similarity`. Sai số dự kiến giảm xấp xỉ theo $1/\sqrt{k}$ khi dùng $k$ hàm băm.

## Thuật ngữ chính

| Thuật ngữ | Cách nói thông thường | Ý nghĩa chính xác |
|------|----------------|----------------------|
| Chuẩn | “Kích thước của vectơ” | Hàm ánh xạ vectơ thành một số vô hướng không âm, thỏa mãn bất đẳng thức tam giác, có tính thuần nhất tuyệt đối và chỉ nhận giá trị 0 tại vectơ không |
| Chuẩn L1 | “Khoảng cách Manhattan” | Tổng các giá trị tuyệt đối của các thành phần. Tạo ra nghiệm thưa trong tối ưu hóa. Ít nhạy cảm với các giá trị ngoại lai |
| Chuẩn L2 | “Khoảng cách Euclid” | Căn bậc hai của tổng bình phương các thành phần. Đo khoảng cách theo đường thẳng trong không gian Euclid |
| Chuẩn Lp | “Chuẩn tổng quát” | Lấy giá trị tuyệt đối của từng thành phần, nâng lên lũy thừa bậc $p$, cộng lại rồi lấy căn bậc $p$. L1 và L2 là hai trường hợp đặc biệt |
| Chuẩn L∞ | “Chuẩn cực đại” hoặc “khoảng cách Chebyshev” | Giá trị tuyệt đối lớn nhất trong các thành phần. Đây là giới hạn của chuẩn Lp khi $p$ tiến tới vô cùng |
| Độ tương đồng cosin | “Góc giữa hai vectơ” | Tích vô hướng được chuẩn hóa bằng cách chia cho tích độ dài của hai vectơ. Giá trị từ -1 đến +1, không phụ thuộc vào độ dài vectơ |
| Khoảng cách cosin | “1 trừ đi độ tương đồng cosin” | Chuyển độ tương đồng cosin thành khoảng cách có giá trị từ 0 đến 2 |
| Tích vô hướng | “Cosin chưa chuẩn hóa” | Tổng các tích của từng cặp thành phần tương ứng. Bằng độ tương đồng cosin nhân với độ dài của vectơ thứ nhất rồi nhân với độ dài của vectơ thứ hai |
| Khoảng cách Mahalanobis | “Khoảng cách có xét đến tương quan” | Khoảng cách L2 trong không gian đã được làm trắng (khử tương quan và chuẩn hóa) bằng ma trận hiệp phương sai của dữ liệu |
| Độ tương đồng Jaccard | “Mức độ trùng nhau giữa hai tập hợp” | Số phần tử trong giao của hai tập hợp chia cho số phần tử trong hợp của chúng. Dùng cho tập hợp, không dùng cho vectơ |
| Khoảng cách chỉnh sửa | “Khoảng cách Levenshtein” | Số thao tác chèn, xóa và thay thế ký tự tối thiểu để biến chuỗi này thành chuỗi khác |
| Độ phân kỳ KL | “Khoảng cách giữa các phân phối” | Không phải khoảng cách đúng nghĩa vì không đối xứng. Đo số bit cần thêm khi dùng $Q$ để mã hóa $P$ |
| Khoảng cách Wasserstein | “Khoảng cách vận chuyển đất” | Lượng công tối thiểu để vận chuyển khối lượng xác suất từ phân phối này sang phân phối khác. Đây là một mêtric đúng nghĩa |
| Tìm kiếm xấp xỉ láng giềng gần nhất | “Tìm kiếm ANN” | Các thuật toán như HNSW, LSH và IVF tìm các điểm gần nhất theo cách xấp xỉ, nhanh hơn nhiều so với tìm kiếm chính xác |
| HNSW | “Thuật toán của cơ sở dữ liệu vectơ” | Đồ thị thế giới nhỏ phân cấp có thể điều hướng. Cấu trúc đồ thị nhiều tầng cho phép tìm kiếm xấp xỉ láng giềng gần nhất một cách nhanh chóng |
| Chính quy hóa L1 | “Lasso” | Cộng chuẩn L1 của vectơ trọng số vào hàm mất mát. Đưa một số trọng số về 0, tạo ra nghiệm thưa |
| Chính quy hóa L2 | “Ridge” hoặc “suy giảm trọng số” | Cộng bình phương chuẩn L2 của vectơ trọng số vào hàm mất mát. Thu nhỏ các trọng số về gần 0 mà không tạo ra nghiệm thưa |
| Elastic Net | “L1 + L2” | Kết hợp chính quy hóa L1 và L2. Với các nhóm đặc trưng có tương quan, cách kết hợp này hiệu quả hơn so với dùng riêng từng phương pháp |

## Tài liệu đọc thêm

- [FAISS: Thư viện tìm kiếm hiệu quả theo độ tương đồng](https://github.com/facebookresearch/faiss) - Thư viện của Meta hỗ trợ tìm kiếm ANN trên quy mô hàng tỷ vectơ
- [Wasserstein GAN (Arjovsky và cộng sự, 2017)](https://arxiv.org/abs/1701.07875) - Bài báo giới thiệu cách áp dụng khoảng cách vận chuyển đất cho GAN
- [Băm nhạy với tính cục bộ (Indyk và Motwani, 1998)](https://dl.acm.org/doi/10.1145/276698.276876) - Thuật toán nền tảng cho tìm kiếm ANN
- [Ước lượng các biểu diễn từ một cách hiệu quả (Mikolov và cộng sự, 2013)](https://arxiv.org/abs/1301.3781) - Công trình về Word2Vec, từ đó độ tương đồng cosin trở thành lựa chọn mặc định khi so sánh các vectơ nhúng
- [Tài liệu về sklearn.neighbors](https://scikit-learn.org/stable/modules/neighbors.html) - Hướng dẫn thực hành về các thước đo khoảng cách và thuật toán tìm kiếm láng giềng trong scikit-learn
