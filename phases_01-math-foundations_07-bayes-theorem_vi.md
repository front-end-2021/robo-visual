# Định lý Bayes

> Xác suất nói về những gì bạn kỳ vọng. Định lý Bayes nói về những gì bạn học được từ bằng chứng.

**Loại:** Thực hành xây dựng
**Ngôn ngữ:** Python, TypeScript
**Kiến thức tiên quyết:** Giai đoạn 1, Bài 06 (Các nguyên lý cơ bản về xác suất)
**Thời lượng:** khoảng 75 phút

## Mục tiêu học tập

- Áp dụng định lý Bayes để tính xác suất hậu nghiệm từ xác suất tiên nghiệm, hàm hợp lý và bằng chứng
- Xây dựng bộ phân loại văn bản Naive Bayes từ đầu, sử dụng làm trơn Laplace và phép tính trong không gian logarit
- So sánh phương pháp ước lượng MLE và MAP, đồng thời giải thích mối tương ứng giữa MAP và kỹ thuật điều chuẩn L2
- Triển khai cập nhật Bayes tuần tự bằng tiên nghiệm liên hợp Beta-Binomial cho kiểm thử A/B

## Vấn đề

Một xét nghiệm y tế có độ chính xác 99%. Bạn nhận được kết quả dương tính. Khả năng thực sự mắc bệnh của bạn là bao nhiêu?

Hầu hết mọi người sẽ trả lời là 99%. Nhưng đáp án thực sự phụ thuộc vào mức độ hiếm gặp của căn bệnh. Nếu cứ 10.000 người mới có 1 người mắc bệnh, thì kết quả dương tính chỉ cho thấy bạn có khoảng 1% khả năng mắc bệnh. 99% kết quả dương tính còn lại là cảnh báo nhầm ở những người khỏe mạnh.

Đây không phải câu hỏi mẹo. Đây chính là định lý Bayes. Mọi bộ lọc thư rác, mọi hệ thống chẩn đoán y tế và mọi mô hình học máy định lượng độ bất định đều sử dụng cách suy luận này. Bạn bắt đầu với một niềm tin, quan sát bằng chứng, rồi cập nhật niềm tin đó.

Nếu xây dựng các hệ thống học máy mà không hiểu điều này, bạn có thể diễn giải sai đầu ra của mô hình, đặt ngưỡng không phù hợp và triển khai những dự đoán có độ tự tin quá mức.

## Khái niệm

### Từ xác suất đồng thời đến định lý Bayes

Trong Bài 06, bạn đã biết xác suất có điều kiện được định nghĩa như sau:

```math
P(A \mid B) = \frac{P(A \text{ and } B)}{P(B)}
```

Tương tự, theo chiều ngược lại:

```math
P(B \mid A) = \frac{P(A \text{ and } B)}{P(A)}
```

Cả hai biểu thức đều có cùng tử số: $P(A \text{ and } B)$. Cho hai biểu thức bằng nhau và biến đổi lại:

```math
\begin{aligned}
P(A \text{ and } B) &= P(A \mid B) \cdot P(B) = P(B \mid A) \cdot P(A) \\[4pt]
&\text{Therefore:} \\[4pt]
P(A \mid B) &= \frac{P(B \mid A) \cdot P(A)}{P(B)}
\end{aligned}
```

Đó chính là định lý Bayes. Bốn đại lượng, một phương trình.

### Bốn thành phần

| Thành phần | Tên gọi | Ý nghĩa |
|------|----------|--------|
| $P(A \mid B)$ | Hậu nghiệm | Niềm tin đã được cập nhật về $A$ sau khi quan sát bằng chứng $B$ |
| $P(B \mid A)$ | Hàm hợp lý | Mức độ có khả năng xuất hiện của bằng chứng $B$ nếu $A$ là đúng |
| $P(A)$ | Tiên nghiệm | Niềm tin của bạn về $A$ trước khi quan sát bất kỳ bằng chứng nào |
| $P(B)$ | Bằng chứng | Tổng xác suất quan sát được $B$ xét trên mọi khả năng |

Đại lượng bằng chứng $P(B)$ đóng vai trò chuẩn hóa. Bạn có thể khai triển nó bằng định luật xác suất toàn phần:

```math
P(B) = P(B \mid A) \cdot P(A) + P(B \mid \text{not } A) \cdot P(\text{not } A)
```

### Ví dụ về xét nghiệm y tế

Một căn bệnh ảnh hưởng đến 1 trong 10.000 người. Xét nghiệm có độ chính xác 99% (phát hiện được 99% người mắc bệnh và cho kết quả dương tính giả trong 1% trường hợp).

```math
\begin{aligned}
P(\text{sick}) &= 0.0001 \quad \text{(prior: disease is rare)} \\
P(\text{positive} \mid \text{sick}) &= 0.99 \quad \text{(likelihood: test catches it)} \\
P(\text{positive} \mid \text{healthy}) &= 0.01 \quad \text{(false positive rate)} \\[6pt]
P(\text{positive}) &= P(\text{positive} \mid \text{sick}) \cdot P(\text{sick}) + P(\text{positive} \mid \text{healthy}) \cdot P(\text{healthy}) \\
&= 0.99 \cdot 0.0001 + 0.01 \cdot 0.9999 \\
&= 0.000099 + 0.009999 \\
&= 0.010098 \\[6pt]
P(\text{sick} \mid \text{positive}) &= P(\text{positive} \mid \text{sick}) \cdot P(\text{sick}) / P(\text{positive}) \\
&= 0.99 \cdot 0.0001 / 0.010098 \\
&= 0.0098 \\
&= 0.98\%
\end{aligned}
```

Dưới 1%. Xác suất tiên nghiệm có ảnh hưởng chi phối. Khi một căn bệnh hiếm gặp, ngay cả xét nghiệm chính xác cũng có thể tạo ra phần lớn kết quả dương tính giả. Đó là lý do bác sĩ yêu cầu thực hiện xét nghiệm xác nhận.

### Ví dụ về bộ lọc thư rác

Bạn nhận được một email có chứa từ "lottery" (xổ số). Liệu đó có phải thư rác không?

```math
\begin{aligned}
P(\text{spam}) &= 0.3 \quad \text{(30\% of email is spam)} \\
P(\text{"lottery"} \mid \text{spam}) &= 0.05 \quad \text{(5\% of spam emails contain "lottery")} \\
P(\text{"lottery"} \mid \text{not spam}) &= 0.001 \quad \text{(0.1\% of legitimate emails contain "lottery")} \\[6pt]
P(\text{"lottery"}) &= 0.05 \cdot 0.3 + 0.001 \cdot 0.7 \\
&= 0.015 + 0.0007 \\
&= 0.0157 \\[6pt]
P(\text{spam} \mid \text{"lottery"}) &= 0.05 \cdot 0.3 / 0.0157 \\
&= 0.955 \\
&= 95.5\%
\end{aligned}
```

Chỉ một từ đã làm xác suất thay đổi từ 30% lên 95,5%. Một bộ lọc thư rác thực tế áp dụng định lý Bayes đồng thời trên hàng trăm từ.

### Naive Bayes: giả định độc lập

Naive Bayes mở rộng phương pháp này cho nhiều đặc trưng bằng cách giả định rằng tất cả đặc trưng độc lập có điều kiện khi đã biết lớp:

```math
P(\text{class} \mid \text{feature}_1, \text{feature}_2, \ldots, \text{feature}_n) = \frac{P(\text{class}) \cdot P(\text{feature}_1 \mid \text{class}) \cdot P(\text{feature}_2 \mid \text{class}) \cdots P(\text{feature}_n \mid \text{class})}{P(\text{feature}_1, \text{feature}_2, \ldots, \text{feature}_n)}
```

Phần "ngây thơ" (naive) nằm ở giả định độc lập. Trong văn bản, sự xuất hiện của các từ không độc lập với nhau ("New" và "York" có mối tương quan). Tuy nhiên, giả định này vẫn hoạt động tốt đáng ngạc nhiên trong thực tế vì bộ phân loại chỉ cần xếp hạng các lớp, chứ không nhất thiết phải tạo ra các xác suất được hiệu chỉnh chính xác.

Vì mẫu số giống nhau đối với tất cả các lớp, bạn có thể bỏ qua nó và chỉ cần so sánh các tử số:

```math
\text{score}(\text{class}) = P(\text{class}) \cdot \prod_i P(\text{feature}_i \mid \text{class})
```

Chọn lớp có điểm số cao nhất.

### Ước lượng hợp lý cực đại (MLE)

Làm thế nào để tính $P(\text{feature} \mid \text{class})$ từ dữ liệu huấn luyện? Hãy đếm số lần xuất hiện.

```math
P(\text{"free"} \mid \text{spam}) = \frac{\text{number of spam emails containing "free"}}{\text{total spam emails}}
```

Đây là MLE: chọn các giá trị tham số khiến dữ liệu quan sát được có khả năng xảy ra cao nhất. Bạn đang tối đa hóa hàm hợp lý; với dữ liệu đếm rời rạc, việc này tương đương với tính tần suất tương đối.

Vấn đề: nếu một từ chưa từng xuất hiện trong thư rác ở tập huấn luyện, MLE sẽ gán cho từ đó xác suất bằng 0. Chỉ một từ chưa từng xuất hiện cũng khiến toàn bộ tích xác suất bằng 0. Hãy khắc phục bằng kỹ thuật làm trơn Laplace:

```math
P(\text{word} \mid \text{class}) = \frac{\text{count}(\text{word}, \text{class}) + 1}{\text{total\_words\_in\_class} + \text{vocabulary\_size}}
```

Việc cộng thêm 1 vào mỗi số đếm đảm bảo không có xác suất nào bằng 0.

Một từ chưa từng xuất hiện trong bất kỳ thông điệp huấn luyện nào sẽ không nằm trong bộ từ vựng. Hàm `predict` bỏ qua từ đó vì nó không cung cấp bằng chứng cho bất kỳ lớp nào.

### Ước lượng hậu nghiệm cực đại (MAP)

MLE đặt câu hỏi: những tham số nào tối đa hóa $P(\text{data} \mid \text{parameters})$?

MAP đặt câu hỏi: những tham số nào tối đa hóa $P(\text{parameters} \mid \text{data})$?

Theo định lý Bayes:

```math
P(\text{parameters} \mid \text{data}) \propto P(\text{data} \mid \text{parameters}) \cdot P(\text{parameters})
```

MAP bổ sung một phân phối tiên nghiệm cho chính các tham số. Nếu bạn cho rằng các tham số nên có giá trị nhỏ, bạn mã hóa niềm tin đó thành một phân phối tiên nghiệm có tác dụng phạt các giá trị lớn. Điều này tương đương với điều chuẩn L2 trong học máy. Thành phần phạt "ridge" trong hồi quy ridge thực chất chính là một phân phối tiên nghiệm Gaussian áp dụng lên các trọng số.

| Phương pháp ước lượng | Tối ưu hóa | Phương pháp tương đương trong ML |
|------------------------|-----------|-------------------------------|
| MLE | $P(\text{data} \mid \text{params})$ | Huấn luyện không điều chuẩn |
| MAP | $P(\text{data} \mid \text{params}) \cdot P(\text{params})$ | Điều chuẩn L2 / L1 |

### Trường phái Bayes và tần suất: khác biệt trong thực tế

Trường phái tần suất xem các tham số là những giá trị cố định nhưng chưa biết. Họ đặt câu hỏi: "Nếu tôi lặp lại thí nghiệm này nhiều lần, điều gì sẽ xảy ra?"

Trường phái Bayes xem các tham số dưới dạng phân phối xác suất. Họ đặt câu hỏi: "Dựa trên những gì đã quan sát, tôi tin điều gì về các tham số?"

Khi xây dựng hệ thống học máy, khác biệt thực tế là:

| Khía cạnh | Trường phái tần suất | Trường phái Bayes |
|----------|---------------------|-------------------|
| Đầu ra | Ước lượng điểm | Phân phối trên các giá trị |
| Độ bất định | Khoảng tin cậy (về quy trình) | Khoảng xác tín (về tham số) |
| Dữ liệu ít | Có thể bị quá khớp | Tiên nghiệm đóng vai trò điều chuẩn |
| Tính toán | Thường nhanh hơn | Thường cần lấy mẫu (MCMC) |

Phần lớn hệ thống ML trong môi trường thực tế sử dụng phương pháp tần suất (SGD, ước lượng điểm). Các phương pháp Bayes phát huy ưu thế khi bạn cần định lượng độ bất định đã được hiệu chỉnh (quyết định y tế, hệ thống quan trọng về an toàn) hoặc khi dữ liệu khan hiếm (học ít mẫu, khởi đầu lạnh).

### Vì sao tư duy Bayes quan trọng đối với ML

Mối liên hệ này sâu sắc hơn một phép so sánh tương tự:

**Tiên nghiệm chính là điều chuẩn.** Phân phối tiên nghiệm Gaussian trên các trọng số tương ứng với điều chuẩn L2. Phân phối tiên nghiệm Laplace tương ứng với điều chuẩn L1. Mỗi khi thêm một thành phần điều chuẩn, bạn đang đưa ra một giả định theo tư duy Bayes về những giá trị tham số mà bạn kỳ vọng.

**Hậu nghiệm thể hiện độ bất định.** Một xác suất dự đoán đơn lẻ không cho bạn biết mô hình tự tin đến mức nào về ước lượng đó. Các phương pháp Bayes cung cấp cho bạn một phân phối: "Tôi cho rằng $P(\text{spam})$ nằm trong khoảng từ 0,8 đến 0,95."

**Cập nhật Bayes chính là học trực tuyến.** Hậu nghiệm của hôm nay trở thành tiên nghiệm của ngày mai. Khi mô hình tiếp nhận dữ liệu mới, nó cập nhật niềm tin từng bước thay vì phải huấn luyện lại từ đầu.

**So sánh mô hình cũng sử dụng tư duy Bayes.** Tiêu chí thông tin Bayes (BIC), hợp lý biên và hệ số Bayes đều sử dụng suy luận Bayes để lựa chọn giữa các mô hình mà không bị quá khớp.

```figure
bayes-update
```

## Xây dựng

### Bước 1: Hàm tính định lý Bayes

```python
def bayes(prior, likelihood, false_positive_rate):
    evidence = likelihood * prior + false_positive_rate * (1 - prior)
    posterior = likelihood * prior / evidence
    return posterior

result = bayes(prior=0.0001, likelihood=0.99, false_positive_rate=0.01)
print(f"P(sick|positive) = {result:.4f}")
```

### Bước 2: Bộ phân loại Naive Bayes

```python
import math
from collections import defaultdict

class NaiveBayes:
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.class_counts = defaultdict(int)
        self.word_counts = defaultdict(lambda: defaultdict(int))
        self.class_word_totals = defaultdict(int)
        self.vocab = set()

    def train(self, documents, labels):
        for doc, label in zip(documents, labels):
            self.class_counts[label] += 1
            words = doc.lower().split()
            for word in words:
                self.word_counts[label][word] += 1
                self.class_word_totals[label] += 1
                self.vocab.add(word)

    def predict(self, document):
        words = [word for word in document.lower().split() if word in self.vocab]
        total_docs = sum(self.class_counts.values())
        vocab_size = len(self.vocab)
        best_class = None
        best_score = float("-inf")
        for cls in self.class_counts:
            score = math.log(self.class_counts[cls] / total_docs)
            for word in words:
                count = self.word_counts[cls].get(word, 0)
                total = self.class_word_totals[cls]
                score += math.log((count + self.smoothing) / (total + self.smoothing * vocab_size))
            if score > best_score:
                best_score = score
                best_class = cls
        return best_class
```

Logarit của xác suất giúp tránh hiện tượng tràn xuống (underflow). Khi nhân nhiều xác suất nhỏ, kết quả có thể nhỏ đến mức kiểu số dấu phẩy động không biểu diễn chính xác được. Cộng các log-xác suất vừa ổn định về mặt số học, vừa tương đương về mặt toán học.

### Bước 3: Huấn luyện bằng dữ liệu thư rác

```python
train_docs = [
    "win free money now",
    "free lottery ticket winner",
    "claim your prize today free",
    "urgent offer free cash",
    "congratulations you won free",
    "meeting tomorrow at noon",
    "project update attached",
    "can we schedule a call",
    "quarterly report review",
    "lunch on thursday sounds good",
    "team standup notes attached",
    "please review the pull request",
]

train_labels = [
    "spam", "spam", "spam", "spam", "spam",
    "ham", "ham", "ham", "ham", "ham", "ham", "ham",
]

classifier = NaiveBayes()
classifier.train(train_docs, train_labels)

test_messages = [
    "free money waiting for you",
    "meeting rescheduled to friday",
    "you won a free prize",
    "please review the attached report",
]

for msg in test_messages:
    print(f"  '{msg}' -> {classifier.predict(msg)}")
```

### Bước 4: Kiểm tra các xác suất đã học được

```python
def show_top_words(classifier, cls, n=5):
    vocab_size = len(classifier.vocab)
    total = classifier.class_word_totals[cls]
    probs = {}
    for word in classifier.vocab:
        count = classifier.word_counts[cls].get(word, 0)
        probs[word] = (count + classifier.smoothing) / (total + classifier.smoothing * vocab_size)
    sorted_words = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    for word, prob in sorted_words[:n]:
        print(f"    {word}: {prob:.4f}")

print("\nTop spam words:")
show_top_words(classifier, "spam")
print("\nTop ham words:")
show_top_words(classifier, "ham")
```

## Sử dụng

Scikit-learn cung cấp các triển khai Naive Bayes sẵn sàng sử dụng trong môi trường thực tế:

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(train_docs)
clf = MultinomialNB()
clf.fit(X_train, train_labels)

X_test = vectorizer.transform(test_messages)
predictions = clf.predict(X_test)
for msg, pred in zip(test_messages, predictions):
    print(f"  '{msg}' -> {pred}")
```

Cùng một thuật toán. CountVectorizer xử lý việc tách token và xây dựng bộ từ vựng. MultinomialNB xử lý nội bộ việc làm trơn và log-xác suất. Phiên bản bạn tự xây dựng từ đầu thực hiện cùng công việc đó chỉ trong 40 dòng.

## Triển khai

Lớp NaiveBayes được xây dựng ở đây minh họa toàn bộ quy trình: tách token, ước lượng xác suất bằng làm trơn Laplace và dự đoán trong không gian logarit. Mã trong `code/bayes.py` có thể chạy xuyên suốt mà không cần phụ thuộc nào ngoài thư viện chuẩn của Python. Phiên bản TypeScript trong `code/bayes.ts` chỉ sử dụng thư viện chuẩn của Node.js.

### Các phân phối tiên nghiệm liên hợp

Khi phân phối tiên nghiệm và hậu nghiệm thuộc cùng một họ phân phối, phân phối tiên nghiệm được gọi là "liên hợp" (conjugate). Điều này giúp việc cập nhật Bayes trở nên đơn giản về mặt đại số: bạn thu được phân phối hậu nghiệm có biểu thức tường minh mà không cần tích phân số.

| Hàm hợp lý | Tiên nghiệm liên hợp | Hậu nghiệm | Ví dụ |
|----------------|-------------------|-----------|---------|
| Bernoulli | $\text{Beta}(a, b)$ | $\text{Beta}(a + \text{successes}, b + \text{failures})$ | Ước lượng độ lệch khi tung đồng xu |
| Normal (phương sai đã biết) | $\text{Normal}(\mu_0, \sigma_0)$ | Normal(trung bình có trọng số, phương sai nhỏ hơn) | Hiệu chuẩn cảm biến |
| Poisson | $\text{Gamma}(a, b)$ | $\text{Gamma}(a + \text{sum of counts}, b + n)$ | Mô hình hóa tốc độ đến |
| Multinomial | $\text{Dirichlet}(\alpha)$ | $\text{Dirichlet}(\alpha + \text{counts})$ | Mô hình hóa chủ đề, mô hình ngôn ngữ |

Điều này quan trọng vì: nếu không có tiên nghiệm liên hợp, bạn cần lấy mẫu Monte Carlo hoặc suy luận biến phân để xấp xỉ phân phối hậu nghiệm. Với tiên nghiệm liên hợp, bạn chỉ cần cập nhật hai con số.

Phân phối Beta là phân phối tiên nghiệm liên hợp phổ biến nhất trong thực tế. $\text{Beta}(a, b)$ biểu diễn niềm tin của bạn về một tham số xác suất. Giá trị trung bình là $a/(a+b)$. Tổng $a+b$ càng lớn thì phân phối càng tập trung (độ tin cậy càng cao).

Một số trường hợp đặc biệt của phân phối tiên nghiệm Beta:
- $\text{Beta}(1, 1)$ = phân phối đều. Bạn chưa có nhận định nào về tham số.
- $\text{Beta}(10, 10)$ = tập trung quanh 0,5. Bạn tin tưởng mạnh rằng tham số nằm gần 0,5.
- $\text{Beta}(1, 10)$ = lệch về phía 0. Bạn tin rằng tham số có giá trị nhỏ.

Quy tắc cập nhật rất đơn giản:

```math
\begin{aligned}
\text{Prior:} \quad & \text{Beta}(a, b) \\
\text{Data:} \quad & s \text{ successes}, f \text{ failures} \\
\text{Posterior:} \quad & \text{Beta}(a + s, b + f)
\end{aligned}
```

Không cần tích phân. Không cần lấy mẫu. Chỉ cần phép cộng.

### Cập nhật Bayes tuần tự

Suy luận Bayes vốn có tính tuần tự. Hậu nghiệm của hôm nay trở thành tiên nghiệm của ngày mai. Đây là cách các hệ thống thực tế học từng bước mà không cần xử lý lại toàn bộ dữ liệu lịch sử.

Ví dụ cụ thể: ước lượng xem một đồng xu có cân bằng hay không.

**Ngày 1: Chưa có dữ liệu.**
Bắt đầu với $\text{Beta}(1, 1)$ -- một phân phối tiên nghiệm đều. Bạn chưa có nhận định nào.
- Giá trị trung bình tiên nghiệm: 0,5
- Phân phối tiên nghiệm đồng đều trên đoạn [0, 1]

**Ngày 2: Quan sát được 7 lần mặt ngửa, 3 lần mặt sấp.**
$\text{Posterior} = \text{Beta}(1 + 7, 1 + 3) = \text{Beta}(8, 4)$
- Giá trị trung bình hậu nghiệm: $8/12 = 0,667$
- Bằng chứng cho thấy đồng xu có xu hướng nghiêng về mặt ngửa

**Ngày 3: Quan sát thêm 5 lần mặt ngửa và 5 lần mặt sấp.**
Sử dụng phân phối hậu nghiệm của ngày hôm qua làm phân phối tiên nghiệm của hôm nay.
$\text{Posterior} = \text{Beta}(8 + 5, 4 + 5) = \text{Beta}(13, 9)$
- Giá trị trung bình hậu nghiệm: $13/22 = 0,591$
- Dữ liệu mới cân bằng đã kéo ước lượng trở lại gần 0,5

```mermaid
graph LR
    A["Prior<br/>Beta(1,1)<br/>mean = 0.50"] -->|"7H, 3T"| B["Posterior 1<br/>Beta(8,4)<br/>mean = 0.67"]
    B -->|"becomes prior"| C["Prior 2<br/>Beta(8,4)"]
    C -->|"5H, 5T"| D["Posterior 2<br/>Beta(13,9)<br/>mean = 0.59"]
```

Thứ tự quan sát không quan trọng. Cập nhật $\text{Beta}(1,1)$ một lần với toàn bộ 12 lần mặt ngửa và 8 lần mặt sấp cũng cho kết quả $\text{Beta}(13, 9)$ -- giống hệt. Cập nhật tuần tự và cập nhật theo lô tương đương về mặt toán học. Tuy nhiên, cập nhật tuần tự cho phép bạn đưa ra quyết định ở từng bước mà không cần lưu trữ dữ liệu thô.

Đây là nền tảng của học trực tuyến trong các hệ thống ML thực tế. Lấy mẫu Thompson cho bài toán bandit, hệ thống gợi ý tăng dần và bộ phát hiện bất thường trên luồng dữ liệu đều sử dụng mô hình này.

### Mối liên hệ với kiểm thử A/B

Kiểm thử A/B thực chất là suy luận Bayes dưới một hình thức khác.

Thiết lập: bạn đang thử nghiệm hai màu nút bấm. Biến thể A (màu xanh dương) và biến thể B (màu xanh lá). Bạn muốn biết biến thể nào nhận được nhiều lượt nhấp hơn.

Quy trình kiểm thử A/B theo phương pháp Bayes:

1. **Tiên nghiệm.** Bắt đầu với $\text{Beta}(1, 1)$ cho cả hai biến thể. Không ưu tiên biến thể nào.
2. **Dữ liệu.** Biến thể A: 50 lượt nhấp trên 1.000 lượt xem. Biến thể B: 65 lượt nhấp trên 1.000 lượt xem.
3. **Hậu nghiệm.**
   - A: $\text{Beta}(1 + 50, 1 + 950) = \text{Beta}(51, 951)$. Giá trị trung bình = 0,051
   - B: $\text{Beta}(1 + 65, 1 + 935) = \text{Beta}(66, 936)$. Giá trị trung bình = 0,066
4. **Ra quyết định.** Tính $P(B > A)$ -- xác suất tỷ lệ chuyển đổi thực sự của B cao hơn A.

Tính giải tích $P(B > A)$ khá khó. Nhưng phương pháp Monte Carlo giúp việc này trở nên đơn giản:

```
1. Draw 100,000 samples from Beta(51, 951)  -> samples_A
2. Draw 100,000 samples from Beta(66, 936)  -> samples_B
3. P(B > A) = fraction of samples where B > A
```

Nếu $P(B > A) > 0,95$, bạn triển khai biến thể B. Nếu giá trị nằm trong khoảng từ 0,05 đến 0,95, bạn tiếp tục thu thập dữ liệu. Nếu $P(B > A) < 0,05$, bạn triển khai biến thể A.

Ưu điểm so với kiểm thử A/B theo trường phái tần suất:
- Bạn nhận được một phát biểu xác suất trực tiếp: "có 97% khả năng B tốt hơn"
- Không còn nhầm lẫn về p-value. Không cần diễn đạt dè dặt kiểu "không thể bác bỏ giả thuyết không".
- Bạn có thể kiểm tra kết quả bất kỳ lúc nào mà không làm tăng tỷ lệ dương tính giả (không có "vấn đề nhìn trộm kết quả").
- Bạn có thể kết hợp kiến thức tiên nghiệm (ví dụ: các thử nghiệm trước cho thấy tỷ lệ chuyển đổi thường nằm trong khoảng 3–8%).

| Khía cạnh | A/B theo trường phái tần suất | A/B theo Bayes |
|----------|------------------------------|----------------|
| Đầu ra | p-value | $P(B > A)$ |
| Diễn giải | "Dữ liệu này bất ngờ đến mức nào nếu A=B?" | "Khả năng B tốt hơn A là bao nhiêu?" |
| Dừng sớm | Làm tăng tỷ lệ dương tính giả | Có thể dừng ở bất kỳ thời điểm nào (nếu chọn tiên nghiệm phù hợp và đặc tả mô hình chính xác) |
| Kiến thức tiên nghiệm | Không sử dụng | Được mã hóa dưới dạng tiên nghiệm Beta |
| Quy tắc quyết định | $p < 0,05$ | $P(B > A) > \text{ngưỡng}$ |

## Bài tập

1. **Nhiều lần xét nghiệm.** Một bệnh nhân có kết quả dương tính hai lần ở hai xét nghiệm độc lập (cả hai đều có độ chính xác 99%, tỷ lệ mắc bệnh là 1 trên 10.000). $P(\text{sick})$ sau cả hai lần xét nghiệm là bao nhiêu? Sử dụng hậu nghiệm từ lần xét nghiệm thứ nhất làm tiên nghiệm cho lần thứ hai.

2. **Ảnh hưởng của làm trơn.** Chạy bộ phân loại thư rác với các giá trị làm trơn 0.01, 0.1, 1.0 và 10.0. Xác suất của các từ đứng đầu thay đổi như thế nào? Điều gì xảy ra khi smoothing=0 và một từ chỉ xuất hiện trong thư không phải thư rác (ham)?

3. **Bổ sung đặc trưng.** Mở rộng lớp NaiveBayes để sử dụng thêm độ dài thông điệp (ngắn/dài) như một đặc trưng bên cạnh số lần xuất hiện của từ. Ước lượng $P(\text{short} \mid \text{spam})$ và $P(\text{short} \mid \text{ham})$ từ dữ liệu huấn luyện, sau đó kết hợp chúng vào điểm số dự đoán.

4. **Tính MAP thủ công.** Với dữ liệu quan sát được (7 lần mặt ngửa trong 10 lần tung đồng xu), hãy tính ước lượng MAP của độ lệch bằng phân phối tiên nghiệm $\text{Beta}(2,2)$. So sánh kết quả với ước lượng MLE ($7/10$).

### Gợi ý

**Bài tập 1.** Gọi `bayes` một lần để lấy hậu nghiệm sau lần xét nghiệm thứ nhất, sau đó gọi lại hàm với hậu nghiệm đó làm tiên nghiệm. `sequential_bayes(prior, likelihood, false_positive_rate, 2)` phải cho cùng kết quả, gần bằng 0,5.

**Bài tập 2.** Tạo một đối tượng `NaiveBayes(smoothing=s)` cho mỗi giá trị, huấn luyện chúng trên cùng một tập dữ liệu và in `top_words` cho từng đối tượng. Khi smoothing bằng 0, một từ chưa từng xuất hiện trong thư rác sẽ có xác suất bằng 0, do đó logarit của xác suất này không xác định.

**Bài tập 3.** Đếm số thông điệp ngắn trong nhóm thư rác và thư không phải thư rác, chia cho tổng số thông điệp của từng lớp, rồi cộng logarit của tỷ lệ đó vào điểm số trong `predict`. Kiểm tra để đảm bảo hai xác suất của mỗi lớp có tổng bằng 1.

**Bài tập 4.** Với phân phối tiên nghiệm $\text{Beta}(\alpha, \beta)$, ước lượng MAP là $\frac{h + \alpha - 1}{n + \alpha + \beta - 2}$. Thay $h = 7$, $n = 10$; kết quả phải nằm giữa MLE (0,7) và mode của phân phối tiên nghiệm (0,5).

## Thuật ngữ chính

| Thuật ngữ | Cách hiểu thông thường | Ý nghĩa thực sự |
|-----------|-----------------------|-----------------|
| Tiên nghiệm (Prior) | "Dự đoán ban đầu của tôi" | $P(\text{hypothesis})$ trước khi quan sát bằng chứng. Trong ML: thành phần điều chuẩn. |
| Hàm hợp lý (Likelihood) | "Dữ liệu phù hợp đến mức nào" | $P(\text{evidence} \mid \text{hypothesis})$. Xác suất xuất hiện của dữ liệu quan sát được theo một giả thuyết cụ thể. |
| Hậu nghiệm (Posterior) | "Niềm tin đã cập nhật của tôi" | $P(\text{hypothesis} \mid \text{evidence})$. Tiên nghiệm nhân với hàm hợp lý, sau đó được chuẩn hóa. |
| Bằng chứng (Evidence) | "Hằng số chuẩn hóa" | $P(\text{data})$ xét trên tất cả giả thuyết. Đảm bảo tổng các xác suất hậu nghiệm bằng 1. |
| Naive Bayes | "Bộ phân loại văn bản đơn giản" | Bộ phân loại giả định các đặc trưng độc lập khi đã biết lớp. Hoạt động tốt dù giả định này không hoàn toàn đúng. |
| Làm trơn Laplace | "Làm trơn cộng một" | Cộng thêm một lượng nhỏ vào số đếm của mọi đặc trưng để tránh xác suất bằng 0 do dữ liệu chưa từng xuất hiện. |
| MLE | "Chỉ cần dùng tần suất" | Chọn tham số tối đa hóa $P(\text{data} \mid \text{parameters})$. Không dùng tiên nghiệm. Có thể bị quá khớp khi dữ liệu ít. |
| MAP | "MLE có thêm tiên nghiệm" | Chọn tham số tối đa hóa $P(\text{data} \mid \text{parameters}) \cdot P(\text{parameters})$. Tương đương với MLE có điều chuẩn. |
| Log-xác suất | "Tính trong không gian logarit" | Sử dụng $\log(P)$ thay cho $P$ để tránh hiện tượng tràn xuống của số dấu phẩy động khi nhân nhiều số nhỏ. |
| Dương tính giả (False positive) | "Cảnh báo nhầm" | Xét nghiệm cho kết quả dương tính nhưng trạng thái thực tế là âm tính. Đây là nguyên nhân dẫn đến ngụy biện tỷ lệ nền. |

## Tài liệu đọc thêm

- [3Blue1Brown: Định lý Bayes](https://www.youtube.com/watch?v=HZGCoVF3YvM) - Giải thích trực quan bằng ví dụ xét nghiệm y tế
- [Stanford CS229: Các thuật toán học sinh (Generative Learning Algorithms)](https://cs229.stanford.edu/main_notes.pdf) - Naive Bayes và mối liên hệ với các mô hình phân biệt
- [Think Bayes](https://greenteapress.com/wp/think-bayes/) - Sách miễn phí về thống kê Bayes kèm mã Python
- [Naive Bayes trong scikit-learn](https://scikit-learn.org/stable/modules/naive_bayes.html) - Các triển khai dùng trong thực tế và thời điểm nên sử dụng từng biến thể
