# Lý thuyết đồ thị cho Machine Learning

> Đồ thị là cấu trúc dữ liệu của các mối quan hệ. Nếu dữ liệu của bạn có các kết nối, bạn cần đến lý thuyết đồ thị.

**Loại:** Xây dựng
**Ngôn ngữ:** Python, TypeScript
**Yêu cầu trước:** Giai đoạn 1, Bài 01-03 (đại số tuyến tính, ma trận)
**Thời gian:** ~90 phút

## Mục tiêu học tập

- Xây dựng một lớp Graph với các biểu diễn ma trận kề/danh sách kề và cài đặt hai thuật toán duyệt BFS, DFS
- Tính Laplacian của đồ thị và dùng các giá trị riêng của nó để phát hiện thành phần liên thông và phân cụm các đỉnh
- Cài đặt một vòng truyền thông điệp kiểu GNN dưới dạng phép nhân với ma trận kề đã chuẩn hóa
- Áp dụng spectral clustering để phân hoạch đồ thị bằng vectơ Fiedler

## Vấn đề

Mạng xã hội, phân tử, cơ sở tri thức, mạng trích dẫn, bản đồ đường đi -- tất cả đều là đồ thị. Machine learning truyền thống coi dữ liệu là các bảng phẳng. Mỗi hàng độc lập với nhau. Mỗi đặc trưng là một cột. Nhưng khi cấu trúc kết nối có vai trò quan trọng, bảng trở nên vô dụng.

Hãy nghĩ về một mạng xã hội. Bạn muốn dự đoán người dùng sẽ mua sản phẩm gì. Lịch sử mua hàng của họ có ý nghĩa. Nhưng lịch sử mua hàng của bạn bè họ còn quan trọng hơn. Chính các kết nối mang theo tín hiệu.

Hoặc hãy nghĩ về một phân tử. Bạn muốn dự đoán phân tử đó có gắn kết với một protein hay không. Các nguyên tử có ý nghĩa, nhưng điều thực sự quan trọng là các nguyên tử liên kết với nhau như thế nào. Chính cấu trúc là dữ liệu.

Mạng nơ-ron đồ thị (Graph Neural Networks - GNN) là lĩnh vực phát triển nhanh nhất trong deep learning. Chúng đóng vai trò cốt lõi trong khám phá thuốc, gợi ý trên mạng xã hội, phát hiện gian lận và suy luận trên đồ thị tri thức. Mọi GNN đều được xây trên cùng một nền tảng: lý thuyết đồ thị cơ bản.

Bạn cần bốn thứ:
1. Một cách biểu diễn đồ thị dưới dạng ma trận (để có thể nhân chúng)
2. Các thuật toán duyệt để khám phá cấu trúc đồ thị
3. Laplacian -- ma trận quan trọng số một trong lý thuyết phổ của đồ thị
4. Truyền thông điệp -- phép toán làm cho GNN hoạt động

## Khái niệm

### Đồ thị: đỉnh và cạnh

Một đồ thị $G = (V, E)$ gồm tập đỉnh (vertex/node) $V$ và tập cạnh $E$. Mỗi cạnh nối hai đỉnh.

**Có hướng và vô hướng.** Trong đồ thị vô hướng, cạnh $(u, v)$ nghĩa là $u$ nối với $v$ VÀ $v$ nối với $u$. Trong đồ thị có hướng (digraph), cạnh $(u, v)$ nghĩa là $u$ trỏ đến $v$, nhưng không nhất thiết ngược lại.

**Có trọng số và không trọng số.** Trong đồ thị không trọng số, cạnh hoặc tồn tại hoặc không. Trong đồ thị có trọng số, mỗi cạnh mang một giá trị số -- khoảng cách, chi phí, cường độ.

| Loại đồ thị | Ví dụ |
|-----------|---------|
| Vô hướng, không trọng số | Mạng bạn bè Facebook |
| Có hướng, không trọng số | Mạng theo dõi (follow) trên Twitter |
| Vô hướng, có trọng số | Bản đồ đường đi (khoảng cách) |
| Có hướng, có trọng số | Liên kết giữa các trang web (điểm PageRank) |

### Ma trận kề

Ma trận kề $A$ là biểu diễn cốt lõi. Với một đồ thị có $n$ đỉnh:

```math
A[i][j] = \begin{cases} 1 & \text{if there is an edge from node } i \text{ to node } j \\ 0 & \text{otherwise} \end{cases}
```

Với đồ thị vô hướng, $A$ là ma trận đối xứng: $A[i][j] = A[j][i]$. Với đồ thị có trọng số, $A[i][j]$ = trọng số của cạnh $(i, j)$.

**Ví dụ -- một tam giác:**

```
Đỉnh: 0, 1, 2
Cạnh: (0,1), (1,2), (0,2)

A = [[0, 1, 1],
     [1, 0, 1],
     [1, 1, 0]]
```

Ma trận kề là đầu vào của mọi GNN. Các phép toán trên ma trận $A$ tương ứng với các phép toán trên đồ thị.

### Bậc (Degree)

Bậc của một đỉnh là số cạnh nối với đỉnh đó. Với đồ thị có hướng, ta có bậc vào (in-degree -- số cạnh đi vào) và bậc ra (out-degree -- số cạnh đi ra).

Ma trận bậc $D$ là ma trận đường chéo:

```math
\begin{aligned}
D[i][i] &= \text{degree of node } i \\
D[i][j] &= 0 \quad \text{for } i \ne j
\end{aligned}
```

Với ví dụ tam giác: $D = \mathop{\mathrm{diag}}(2, 2, 2)$ vì mỗi đỉnh đều nối với hai đỉnh khác.

Bậc cho biết tầm quan trọng của đỉnh. Bậc cao = đỉnh hub. Phân phối bậc của một mạng hé lộ cấu trúc của nó. Mạng xã hội tuân theo luật lũy thừa (ít hub, nhiều đỉnh lá). Đồ thị ngẫu nhiên có bậc phân phối theo Poisson.

### BFS và DFS

Hai thuật toán duyệt đồ thị cơ bản. Bạn cần cả hai.

**Tìm kiếm theo chiều rộng (BFS):** Duyệt hết các đỉnh kề trước, rồi mới đến đỉnh kề của đỉnh kề. Dùng hàng đợi (FIFO).

```
BFS từ đỉnh 0:
  Thăm 0
  Hàng đợi: [1, 2]        (các đỉnh kề của 0)
  Thăm 1
  Hàng đợi: [2, 3]        (thêm các đỉnh kề của 1)
  Thăm 2
  Hàng đợi: [3]           (các đỉnh kề của 2 đã được thăm)
  Thăm 3
  Hàng đợi: []            (xong)
```

BFS tìm được đường đi ngắn nhất trong đồ thị không trọng số. Khoảng cách từ đỉnh xuất phát tới một đỉnh bất kỳ bằng đúng cấp BFS tại đó đỉnh này được phát hiện lần đầu. Vì vậy BFS được dùng để tính khoảng cách theo số chặng (hop) trong mạng xã hội.

**Tìm kiếm theo chiều sâu (DFS):** Đi sâu nhất có thể trước khi quay lui. Dùng ngăn xếp (LIFO) hoặc đệ quy.

```
DFS từ đỉnh 0:
  Thăm 0
  Ngăn xếp: [1, 2]        (các đỉnh kề của 0)
  Thăm 2               (lấy từ ngăn xếp)
  Ngăn xếp: [1, 3]         (thêm các đỉnh kề của 2)
  Thăm 3               (lấy từ ngăn xếp)
  Ngăn xếp: [1]
  Thăm 1               (lấy từ ngăn xếp)
  Ngăn xếp: []             (xong)
```

DFS hữu ích cho:
- Tìm các thành phần liên thông (chạy DFS từ các đỉnh chưa thăm)
- Phát hiện chu trình (các cạnh quay về trong cây DFS)
- Sắp xếp topo (đảo ngược thứ tự kết thúc của DFS)

| Thuật toán | Cấu trúc dữ liệu | Tìm được | Trường hợp sử dụng |
|-----------|---------------|-------|----------|
| BFS | Hàng đợi | Đường đi ngắn nhất | Khoảng cách trong mạng xã hội, duyệt đồ thị tri thức |
| DFS | Ngăn xếp | Thành phần liên thông, chu trình | Kiểm tra liên thông, sắp xếp topo |

### Laplacian của đồ thị

$L = D - A$. Ma trận quan trọng nhất trong lý thuyết phổ của đồ thị.

Với tam giác:

```math
D = \begin{bmatrix} 2 & 0 & 0 \\ 0 & 2 & 0 \\ 0 & 0 & 2 \end{bmatrix} \qquad A = \begin{bmatrix} 0 & 1 & 1 \\ 1 & 0 & 1 \\ 1 & 1 & 0 \end{bmatrix} \qquad L = \begin{bmatrix} 2 & -1 & -1 \\ -1 & 2 & -1 \\ -1 & -1 & 2 \end{bmatrix}
```

Laplacian có những tính chất đáng chú ý:

1. **$L$ là ma trận bán xác định dương.** Mọi giá trị riêng đều $\ge 0$.

2. **Số giá trị riêng bằng 0 bằng số thành phần liên thông.** Một đồ thị liên thông có đúng một giá trị riêng bằng 0. Một đồ thị có 3 thành phần rời rạc sẽ có ba giá trị riêng bằng 0.

3. **Giá trị riêng dương nhỏ nhất (giá trị Fiedler) đo mức độ liên thông.** Giá trị Fiedler lớn nghĩa là đồ thị liên thông tốt. Giá trị Fiedler nhỏ nghĩa là đồ thị có một điểm yếu -- một điểm nghẽn (bottleneck).

4. **Vectơ riêng ứng với giá trị Fiedler (vectơ Fiedler) hé lộ cách cắt tốt nhất.** Các đỉnh mang giá trị dương thuộc một nhóm, các đỉnh mang giá trị âm thuộc nhóm còn lại. Đây chính là spectral clustering.

```mermaid
graph TD
    subgraph "Từ đồ thị đến ma trận"
        G["Đồ thị G"] --> A["Ma trận kề A"]
        G --> D["Ma trận bậc D"]
        A --> L["Laplacian L = D - A"]
        D --> L
    end
    subgraph "Phân tích phổ"
        L --> E["Giá trị riêng của L"]
        L --> V["Vectơ riêng của L"]
        E --> C["Thành phần liên thông (các giá trị 0)"]
        E --> F["Mức độ liên thông (giá trị Fiedler)"]
        V --> S["Spectral clustering"]
    end
```

### Tính chất phổ (Spectral Properties)

Các giá trị riêng của ma trận kề và Laplacian hé lộ các tính chất cấu trúc mà không cần duyệt đồ thị.

**Spectral clustering** hoạt động như sau:
1. Tính Laplacian $L$
2. Tìm $k$ vectơ riêng nhỏ nhất của $L$ (bỏ qua vectơ riêng đầu tiên, vốn toàn số 1 với đồ thị liên thông)
3. Dùng các vectơ riêng đó làm tọa độ mới cho từng đỉnh
4. Chạy $k$-means trên các tọa độ đó

Tại sao cách này hiệu quả? Các vectơ riêng của $L$ mã hóa những hàm "mượt" nhất trên đồ thị. Những đỉnh liên thông chặt với nhau sẽ nhận giá trị vectơ riêng gần giống nhau. Những đỉnh bị ngăn cách bởi một điểm nghẽn sẽ nhận giá trị khác nhau. Các vectơ riêng tự nhiên tách các cụm ra.

**Liên hệ với bước đi ngẫu nhiên.** Laplacian chuẩn hóa liên quan đến các bước đi ngẫu nhiên trên đồ thị. Phân phối dừng của một bước đi ngẫu nhiên tỷ lệ với bậc của đỉnh. Thời gian trộn (bước đi hội tụ nhanh hay chậm) phụ thuộc vào khe phổ (spectral gap).

### Truyền thông điệp (Message Passing)

Phép toán cốt lõi của Graph Neural Networks. Mỗi đỉnh thu thập thông điệp từ các đỉnh kề, tổng hợp chúng lại và cập nhật trạng thái của chính mình.

```math
h_v^{(k+1)} = \text{UPDATE}\left(h_v^{(k)}, \text{AGGREGATE}\left(\{h_u^{(k)} : u \in \text{neighbors}(v)\}\right)\right)
```

Ở dạng đơn giản nhất, AGGREGATE = trung bình cộng, và UPDATE = biến đổi tuyến tính + hàm kích hoạt:

```math
h_v^{(k+1)} = \sigma\left(W \cdot \text{mean}\left(\{h_u^{(k)} : u \in \text{neighbors}(v)\}\right)\right)
```

Đây thực chất chỉ là phép nhân ma trận. Nếu $H$ là ma trận chứa đặc trưng của mọi đỉnh và $A$ là ma trận kề:

```math
H^{(k+1)} = \sigma\left(A_{\text{norm}} H^{(k)} W\right)
```

trong đó $A_{\text{norm}}$ là ma trận kề đã chuẩn hóa (tổng mỗi hàng bằng 1).

Một vòng truyền thông điệp cho phép mỗi đỉnh "nhìn thấy" các đỉnh kề trực tiếp của mình. Hai vòng cho phép nó nhìn thấy đỉnh kề của đỉnh kề. $K$ vòng cung cấp cho mỗi đỉnh thông tin từ vùng láng giềng cách $K$ bước (K-hop).

```mermaid
graph LR
    subgraph "Vòng 0"
        A0["Đỉnh A: [1,0]"]
        B0["Đỉnh B: [0,1]"]
        C0["Đỉnh C: [1,1]"]
    end
    subgraph "Vòng 1 (tổng hợp từ các đỉnh kề)"
        A1["Đỉnh A: avg(B,C) = [0.5, 1.0]"]
        B1["Đỉnh B: avg(A,C) = [1.0, 0.5]"]
        C1["Đỉnh C: avg(A,B) = [0.5, 0.5]"]
    end
    A0 --> A1
    B0 --> A1
    C0 --> A1
    A0 --> B1
    C0 --> B1
    A0 --> C1
    B0 --> C1
```

### Khái niệm và ứng dụng trong ML

| Khái niệm | Ứng dụng ML |
|---------|---------------|
| Ma trận kề | Biểu diễn đầu vào của GNN |
| Laplacian của đồ thị | Spectral clustering, phát hiện cộng đồng |
| BFS/DFS | Duyệt đồ thị tri thức, tìm đường đi |
| Phân phối bậc | Tầm quan trọng của đỉnh, kỹ thuật đặc trưng |
| Truyền thông điệp | Các tầng GNN (GCN, GAT, GraphSAGE) |
| Giá trị riêng của L | Phát hiện cộng đồng, phân hoạch đồ thị |
| Spectral clustering | Phân nhóm đỉnh không giám sát |
| PageRank | Tầm quan trọng của đỉnh, tìm kiếm web |

```figure
graph-degree-distribution
```

## Xây dựng

### Bước 1: Lớp Graph cài đặt từ đầu

```python
class Graph:
    def __init__(self, n_nodes, directed=False):
        self.n = n_nodes
        self.directed = directed
        self.adj = {i: {} for i in range(n_nodes)}

    def add_edge(self, u, v, weight=1.0):
        self.adj[u][v] = weight
        if not self.directed:
            self.adj[v][u] = weight

    def neighbors(self, node):
        return list(self.adj[node].keys())

    def degree(self, node):
        return len(self.adj[node])

    def weighted_degree(self, node):
        return sum(self.adj[node].values())

    def adjacency_matrix(self):
        import numpy as np
        A = np.zeros((self.n, self.n))
        for u in range(self.n):
            for v, w in self.adj[u].items():
                A[u][v] = w
        return A

    def degree_matrix(self):
        import numpy as np
        D = np.zeros((self.n, self.n))
        for i in range(self.n):
            D[i][i] = self.weighted_degree(i)
        return D

    def laplacian(self):
        return self.degree_matrix() - self.adjacency_matrix()
```

Danh sách kề (`self.adj`) lưu các đỉnh kề một cách hiệu quả. Phần chuyển đổi sang ma trận kề dùng numpy vì mọi phép toán phổ đều cần đến nó.

### Bước 2: BFS và DFS

```python
from collections import deque

def bfs(graph, start):
    visited = set()
    order = []
    distances = {}
    queue = deque([(start, 0)])
    visited.add(start)
    while queue:
        node, dist = queue.popleft()
        order.append(node)
        distances[node] = dist
        for neighbor in graph.neighbors(node):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))
    return order, distances


def dfs(graph, start):
    visited = set()
    order = []
    stack = [start]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        for neighbor in reversed(graph.neighbors(node)):
            if neighbor not in visited:
                stack.append(neighbor)
    return order
```

BFS dùng deque (hàng đợi hai đầu) để popleft với chi phí $O(1)$. DFS dùng danh sách làm ngăn xếp. Cả hai đều thăm mỗi đỉnh đúng một lần -- thời gian $O(V + E)$.

### Bước 3: Thành phần liên thông và giá trị riêng của Laplacian

```python
def connected_components(graph):
    visited = set()
    components = []
    for node in range(graph.n):
        if node not in visited:
            order, _ = bfs(graph, node)
            visited.update(order)
            components.append(order)
    return components


def laplacian_eigenvalues(graph):
    import numpy as np
    L = graph.laplacian()
    eigenvalues = np.linalg.eigvalsh(L)
    return eigenvalues
```

`eigvalsh` dành cho ma trận đối xứng -- Laplacian luôn đối xứng với đồ thị vô hướng. Nó trả về các giá trị riêng theo thứ tự tăng dần. Đếm số giá trị bằng 0 để biết số thành phần liên thông.

### Bước 4: Spectral clustering

```python
def spectral_clustering(graph, k=2):
    import numpy as np
    L = graph.laplacian()
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    features = eigenvectors[:, 1:k+1]

    labels = np.zeros(graph.n, dtype=int)
    for i in range(graph.n):
        if features[i, 0] >= 0:
            labels[i] = 0
        else:
            labels[i] = 1
    return labels
```

Với $k=2$, dấu của vectơ Fiedler chia đồ thị thành hai cụm. Với $k>2$, bạn sẽ chạy $k$-means trên $k$ vectơ riêng đầu tiên (loại trừ vectơ riêng tầm thường toàn số 1).

### Bước 5: Truyền thông điệp

```python
def message_passing(graph, features, weight_matrix):
    import numpy as np
    A = graph.adjacency_matrix()
    row_sums = A.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    A_norm = A / row_sums
    aggregated = A_norm @ features
    output = aggregated @ weight_matrix
    return output
```

Đây là một vòng truyền thông điệp của GNN. Đặc trưng mới của mỗi đỉnh là trung bình có trọng số của đặc trưng các đỉnh kề, sau đó được biến đổi bởi ma trận trọng số. Xếp chồng nhiều vòng để lan truyền thông tin xa hơn.

## Sử dụng

Với networkx và numpy, các phép toán tương tự chỉ gồm một dòng lệnh:

```python
import networkx as nx
import numpy as np

G = nx.karate_club_graph()

A = nx.adjacency_matrix(G).toarray()
L = nx.laplacian_matrix(G).toarray()

eigenvalues = np.linalg.eigvalsh(L.astype(float))
print(f"Smallest eigenvalues: {eigenvalues[:5]}")
print(f"Connected components: {nx.number_connected_components(G)}")

communities = nx.community.greedy_modularity_communities(G)
print(f"Communities found: {len(communities)}")

pr = nx.pagerank(G)
top_nodes = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:5]
print(f"Top 5 PageRank nodes: {top_nodes}")
```

networkx xử lý đồ thị ở mọi quy mô với các backend C được tối ưu. Hãy dùng nó trong sản phẩm thực tế. Dùng bản cài đặt từ đầu của bạn để hiểu nó hoạt động thế nào.

### Phân tích phổ với numpy

```python
import numpy as np

A = np.array([
    [0, 1, 1, 0, 0],
    [1, 0, 1, 0, 0],
    [1, 1, 0, 1, 0],
    [0, 0, 1, 0, 1],
    [0, 0, 0, 1, 0]
])

D = np.diag(A.sum(axis=1))
L = D - A

eigenvalues, eigenvectors = np.linalg.eigh(L)
print(f"Eigenvalues: {np.round(eigenvalues, 4)}")
print(f"Fiedler value: {eigenvalues[1]:.4f}")
print(f"Fiedler vector: {np.round(eigenvectors[:, 1], 4)}")

fiedler = eigenvectors[:, 1]
group_a = np.where(fiedler >= 0)[0]
group_b = np.where(fiedler < 0)[0]
print(f"Cluster A: {group_a}")
print(f"Cluster B: {group_b}")
```

Vectơ Fiedler đảm nhận phần việc nặng nhất. Các phần tử dương thuộc một cụm, các phần tử âm thuộc cụm kia. Không cần tối ưu lặp -- chỉ cần một phép phân tích giá trị riêng duy nhất.

## Bàn giao

Bài học này tạo ra:
- `outputs/skill-graph-analysis.md` -- tài liệu tham khảo kỹ năng dành cho việc phân tích dữ liệu có cấu trúc đồ thị

## Mối liên hệ

| Khái niệm | Xuất hiện ở đâu |
|---------|------------------|
| Ma trận kề | Đầu vào của GCN, GAT, GraphSAGE |
| Laplacian | Spectral clustering, bộ lọc ChebNet |
| BFS | Duyệt đồ thị tri thức, truy vấn đường đi ngắn nhất |
| Truyền thông điệp | Mọi tầng GNN, neural message passing |
| Khe phổ | Khả năng liên thông của đồ thị, thời gian trộn của bước đi ngẫu nhiên |
| Phân phối bậc | Mạng theo luật lũy thừa (power-law), kỹ thuật đặc trưng cho đỉnh |
| Thành phần liên thông | Tiền xử lý, xử lý đồ thị không liên thông |
| PageRank | Xếp hạng tầm quan trọng của đỉnh, khởi tạo attention |

GNN xứng đáng được đề cập riêng. Phép tích chập đồ thị trong GCN (Kipf & Welling, 2017) sử dụng ma trận kề được cộng thêm khuyên (self-loop), $\hat{A} = A + I$:

```math
H^{(l+1)} = \sigma\left(\hat{D}^{-1/2} \hat{A} \hat{D}^{-1/2} H^{(l)} W^{(l)}\right)
```

trong đó $\hat{A} = A + I$ (ma trận kề cộng khuyên) và $\hat{D}$ là ma trận bậc của $\hat{A}$. Các khuyên đảm bảo mỗi đỉnh đưa cả đặc trưng của chính mình vào quá trình tổng hợp. Đây chính xác là truyền thông điệp với chuẩn hóa đối xứng. $\hat{D}^{-1/2} \hat{A} \hat{D}^{-1/2}$ chính là ma trận kề đã chuẩn hóa. Laplacian xuất hiện ở đây vì phép chuẩn hóa này liên quan đến $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$. Hiểu được Laplacian là hiểu được vì sao GCN hoạt động.

## Bài tập

1. **Tự cài đặt PageRank.** Bắt đầu với các điểm số đều nhau. Ở mỗi bước: score(v) = (1-d)/n + d * sum(score(u)/out_degree(u)) với mọi u trỏ đến v. Dùng d=0.85. Chạy đến khi hội tụ (độ thay đổi < 1e-6). Thử trên một đồ thị web nhỏ.

2. **Tìm cộng đồng bằng spectral clustering.** Tạo một đồ thị có hai cụm tách biệt rõ ràng (ví dụ, hai clique nối với nhau bằng một cạnh duy nhất). Chạy spectral clustering và kiểm tra nó tìm ra đúng cách phân tách. Điều gì xảy ra khi bạn thêm nhiều cạnh nối giữa hai cụm hơn?

3. **Cài đặt thuật toán Dijkstra** để tìm đường đi ngắn nhất trong đồ thị có trọng số. So sánh kết quả với BFS trên cùng một đồ thị với trọng số đều bằng nhau.

4. **Xây dựng mạng truyền thông điệp 2 tầng.** Áp dụng truyền thông điệp hai lần với hai ma trận trọng số khác nhau. Chứng minh rằng sau 2 vòng, mỗi đỉnh có thông tin từ vùng láng giềng cách 2 bước của mình.

5. **Phân tích một đồ thị thực tế.** Dùng đồ thị Karate Club (34 đỉnh, 78 cạnh). Tính phân phối bậc, giá trị riêng của Laplacian, và spectral clustering. So sánh kết quả spectral clustering với cách phân tách ground truth đã biết.

### Gợi ý

**Bài tập 1.** Dùng công thức trong đề bài. Một đỉnh không có cạnh đi ra phải chia đều điểm số của nó cho tất cả các đỉnh, nếu không tổng điểm sẽ nhỏ hơn 1. Kiểm tra rằng các điểm số cộng lại bằng 1 sau mỗi bước và so sánh kết quả của bạn với `pagerank(graph)`.

**Bài tập 2.** Xây hai clique bằng `add_edge`, nối chúng với nhau bằng một cạnh, rồi gọi `spectral_clustering(graph, k=2)`. Kiểm tra rằng mỗi clique nhận một nhãn. Khi bạn thêm các cạnh chéo, in giá trị riêng nhỏ thứ hai của `laplacian()`, giá trị này sẽ tăng dần khi hai nhóm hoà vào nhau.

**Bài tập 3.** Dùng hàng đợi ưu tiên với `heapq` và luôn mở rộng đỉnh có khoảng cách đã biết nhỏ nhất. Đặt mọi trọng số bằng 1 và kiểm tra rằng mỗi khoảng cách Dijkstra bằng đúng cấp BFS của đỉnh đó trong `bfs(graph, start)`.

**Bài tập 4.** Dùng ma trận đơn vị làm `features`, để mỗi cột đánh dấu một đỉnh, rồi áp dụng `message_passing` hai lần. Khi đó các phần tử khác 0 trong hàng của đỉnh $v$ cho biết những đỉnh nào đã tới được $v$. So sánh tập đó với các đỉnh cách không quá 2 theo tìm kiếm theo chiều rộng.

**Bài tập 5.** `networkx.karate_club_graph()` cho danh sách cạnh và ground truth trong thuộc tính đỉnh `club`. Sao chép các cạnh vào một đối tượng `Graph` và kiểm tra rằng nó có 34 đỉnh và 78 cạnh. So sánh nhãn từ `spectral_clustering` với giá trị `club`, và cho phép tên hai nhãn bị hoán đổi cho nhau.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Nghĩa thực sự |
|------|----------------|----------------------|
| Đồ thị | "Các đỉnh và các cạnh" | Cấu trúc toán học $G=(V,E)$ mã hóa các quan hệ theo cặp |
| Ma trận kề | "Bảng kết nối" | Ma trận $n \times n$ trong đó $A[i][j] = 1$ nếu đỉnh $i$ và $j$ nối với nhau |
| Bậc | "Một đỉnh kết nối mạnh cỡ nào" | Số cạnh chạm vào một đỉnh |
| Laplacian | "D trừ A" | $L = D - A$, ma trận mà các giá trị riêng của nó hé lộ cấu trúc đồ thị |
| Giá trị Fiedler | "Khả năng liên thông đại số" | Giá trị riêng dương nhỏ nhất của $L$, đo mức độ liên thông của đồ thị |
| BFS | "Tìm kiếm theo từng cấp" | Thuật toán duyệt thăm tất cả các đỉnh kề trước khi đi sâu hơn, tìm được đường đi ngắn nhất |
| DFS | "Đi sâu trước" | Thuật toán duyệt đi hết một đường trước khi quay lui |
| Truyền thông điệp | "Các đỉnh nói chuyện với đỉnh kề" | Mỗi đỉnh tổng hợp thông tin từ các đỉnh kề của mình, cốt lõi của GNN |
| Spectral clustering | "Phân cụm bằng vectơ riêng" | Phân hoạch đồ thị bằng các vectơ riêng của Laplacian |
| Thành phần liên thông | "Một mảnh rời rạc" | Đồ thị con cực đại mà từ mọi đỉnh đều đi đến được mọi đỉnh khác |

## Đọc thêm

- **Kipf & Welling (2017)** -- "Semi-Supervised Classification with Graph Convolutional Networks." Bài báo khai sinh GNN hiện đại. Chứng minh rằng tích chập đồ thị phổ có thể rút gọn thành truyền thông điệp.
- **Spielman (2012)** -- Giáo trình bài giảng "Spectral Graph Theory". Tài liệu nhập môn kinh điển về Laplacian, khe phổ và phân hoạch đồ thị.
- **Hamilton (2020)** -- "Graph Representation Learning." Sách bao phủ GNN từ nền tảng đến ứng dụng.
- **Bronstein et al. (2021)** -- "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges." Bài báo trình bày khung lý thuyết thống nhất.
- **Veličković et al. (2018)** -- "Graph Attention Networks." Mở rộng truyền thông điệp bằng cơ chế attention.
