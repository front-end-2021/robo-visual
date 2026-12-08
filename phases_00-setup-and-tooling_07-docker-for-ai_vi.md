# Docker for AI

> Container biến câu nói "trên máy tôi chạy bình thường mà" thành dĩ vãng.

**Loại bài:** Thực hành xây dựng (Build)

**Ngôn ngữ/Công cụ:** Docker

**Yêu cầu tiên quyết:** Giai đoạn 0, Bài  01 và  03

**Time:** ~60 phút

## Mục tiêu học tập

- Xây dựng Docker image hỗ trợ GPU với CUDA, PyTorch và các thư viện AI từ một Dockerfile.
- Gắn kết (mount) các thư mục trên máy chủ làm volume để lưu trữ bền vững mô hình, tập dữ liệu và mã nguồn qua các lần build lại container.
- Cấu hình NVIDIA Container Toolkit để cấp quyền truy cập GPU vào bên trong container.
- Điều phối các ứng dụng AI đa dịch vụ (máy chủ suy luận + cơ sở dữ liệu vector) bằng Docker Compose.

## Vấn đề đặt ra

Bạn huấn luyện một mô hình trên laptop của mình với PyTorch 2.3, CUDA 12.4 và Python 3.12. Đồng nghiệp của bạn lại dùng PyTorch 2.1, CUDA 11.8 và Python 3.10. Mô hình của bạn bị lỗi (crash) khi chạy trên máy của họ. Nhưng với Dockerfile, nó chạy mượt trên cả hai máy.
Các dự án AI là cơn ác mộng về sự phụ thuộc (dependency). Một hệ thống điển hình bao gồm Python, PyTorch, driver CUDA, cuDNN, các thư viện C cấp hệ thống và những gói chuyên biệt như `flash-attn` đòi hỏi phiên bản trình biên dịch chính xác tuyệt đối. Docker đóng gói tất cả những thứ này thành một image duy nhất chạy giống hệt nhau ở mọi nơi.

## Khái niệm

Docker bọc mã nguồn, môi trường chạy (runtime), thư viện và các công cụ hệ thống của bạn vào một đơn vị cô lập gọi là container. Hãy hình dung nó như một máy ảo (VM) siêu nhẹ, ngoại trừ việc nó dùng chung nhân (kernel) của hệ điều hành máy chủ thay vì chạy nhân riêng, nên khởi động chỉ mất vài giây thay vì vài phút.

```mermaid
graph TD
    subgraph without["Không dùng Docker"]
        A1["Máy của bạn<br/>Python 3.12<br/>CUDA 12.4<br/>PyTorch 2.3"] -->|lỗi| X1["???"]
        A2["Máy đồng nghiệp<br/>Python 3.10<br/>CUDA 11.8<br/>PyTorch 2.1"] -->|lỗi| X2["???"]
        A3["Máy chủ<br/>Python 3.11<br/>CUDA 12.1<br/>PyTorch 2.2"] -->|lỗi| X3["???"]
    end

    subgraph with_docker["Dùng Docker — Cùng một image ở mọi nơi"]
        B1["Máy của bạn<br/>Python 3.12 | CUDA 12.4<br/>PyTorch 2.3 | Mã nguồn của bạn"]
        B2["Máy đồng nghiệp<br/>Python 3.12 | CUDA 12.4<br/>PyTorch 2.3 | Mã nguồn của bạn"]
        B3["Máy chủ<br/>Python 3.12 | CUDA 12.4<br/>PyTorch 2.3 | Mã nguồn của bạn"]
    end
```

### Tại sao các dự án AI cần Docker hơn hầu hết các lĩnh vực khác

1. **Driver GPU rất dễ xung đột.** Mã nguồn viết cho CUDA 12.4 sẽ không chạy được trên CUDA 11.8. Docker cô lập bộ công cụ CUDA bên trong container trong khi vẫn chia sẻ driver GPU của máy chủ thông qua NVIDIA Container Toolkit.

2. **Trọng số (weights) mô hình rất nặng.** Một mô hình 7 tỷ tham số (7B) chiếm tới 14 GB ở định dạng fp16. Bạn chắc chắn không muốn tải lại nó mỗi lần build lại môi trường. Docker volume cho phép bạn gắn kết (mount) thư mục chứa mô hình từ máy chủ vào container.

3. **Kiến trúc đa dịch vụ rất phổ biến.** Một ứng dụng AI thực tế không chỉ là một file script Python đơn lẻ. Nó bao gồm máy chủ suy luận (inference server), cơ sở dữ liệu vector cho RAG, và có thể cả giao diện web. Docker Compose điều phối tất cả những thành phần này chỉ với một câu lệnh.

### Từ vựng cốt lõi

| Thuật ngữ | Ý nghĩa |
|------|---------------|
| Image | Một khuôn mẫu chỉ đọc (read-only). Chính là "công thức" của bạn, được tạo ra từ Dockerfile |
| Container | Một thực thể đang chạy của image. Chính là "căn bếp" của bạn |
| Dockerfile | Các chỉ dẫn để xây dựng nên một image, từng lớp (layer) một |
| Volume | Bộ nhớ lưu trữ bền vững, tồn tại ngay cả khi container khởi động lại |
| docker-compose | Công cụ để định nghĩa và chạy các ứng dụng nhiều container thông qua file YAML |

### Các mô hình container phổ biến trong AI

```
Dev Container (Container phát triển)
  Đầy đủ công cụ. Hỗ trợ trình soạn thảo, Jupyter, công cụ gỡ lỗi (debug).
  Dùng trong quá trình phát triển và thử nghiệm.

Training Container (Container huấn luyện)
  Tối giản. Chỉ chứa script huấn luyện và các thư viện phụ thuộc.
  Chạy trên các cụm GPU. Không trình soạn thảo, không Jupyter..

Inference Container (Container suy luận)
  Tối ưu cho việc phục vụ (serving). Image nhỏ gọn, khởi động nguội (cold start) nhanh.
  Chạy phía sau bộ cân bằng tải (load balancer) trong môi trường production.
```

```figure
s0-image-layers
```

## Thực hành xây dựng

### Bước 1: Cài đặt Docker

```bash
# macOS
brew install --cask docker
open /Applications/Docker.app

# Ubuntu
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
# Đăng xuất và đăng nhập lại để thay đổi nhóm quyền có hiệu lực
```

Kiểm tra cài đặt:

```bash
docker --version
docker run hello-world
```

### Bước 2: Cài đặt NVIDIA Container Toolkit (Dành cho Linux có GPU NVIDIA)

Công cụ này giúp các container Docker truy cập được vào GPU của bạn. Người dùng macOS và Windows (WSL2) có thể bỏ qua bước này vì Docker Desktop xử lý việc truyền tải GPU (GPU passthrough) theo cách khác trên các nền tảng đó.

```bash
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Kiểm tra quyền truy cập GPU bên trong container:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Nếu bạn thấy thông tin GPU của mình hiện ra, bộ công cụ đã hoạt động.

### Bước 3: Hiểu về các Base Image (Image nền)

Chọn đúng base image sẽ giúp bạn tiết kiệm hàng giờ đồng hồ gỡ lỗi.

```
nvidia/cuda:12.4.1-devel-ubuntu22.04
  Đầy đủ bộ công cụ CUDA. Bao gồm cả trình biên dịch.
  Dùng cho: build các gói cần nvcc (như flash-attn, bitsandbytes)
  Dung lượng: ~4 GB

nvidia/cuda:12.4.1-runtime-ubuntu22.04
  Chỉ có CUDA runtime. Không có trình biên dịch.
  Dùng cho: chạy mã nguồn đã được build sẵn
  Dung lượng: ~1.5 GB

pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
  Cài sẵn PyTorch trên nền CUDA.
  Dùng cho: bỏ qua bước tự cài đặt PyTorch
  Dung lượng: ~6 GB

python:3.12-slim
  Không có CUDA. Chỉ chạy CPU.
  Dùng cho: suy luận (inference) trên CPU, các công cụ gọn nhẹ
  Dung lượng: ~150 MB
```

### Bước 4: Viết Dockerfile cho phát triển AI

Dưới đây là nội dung file `code/Dockerfile`. Hãy cùng xem qua từng phần:

```dockerfile
FROM --platform=linux/amd64 nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    git \
    curl \
    build-essential \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

RUN curl -sSL https://raw.githubusercontent.com/pypa/get-pip/3b73145063be545b649ad9ca83ea8da5fc915a4f/public/get-pip.py -o /tmp/get-pip.py \
    && echo "a341e1a43e38001c551a1508a73ff23636a11970b61d901d9a1cad2a18f57055  /tmp/get-pip.py" | sha256sum -c - \
    && python /tmp/get-pip.py \
    && rm /tmp/get-pip.py \
    && update-alternatives --install /usr/bin/pip pip /usr/local/bin/pip3.12 1

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

RUN python -m pip install --no-cache-dir \
    torch==2.6.0+cu124 \
    torchvision==0.21.0+cu124 \
    torchaudio==2.6.0+cu124 \
    --index-url https://download.pytorch.org/whl/cu124

RUN python -m pip install --no-cache-dir \
    numpy \
    pandas \
    scikit-learn \
    matplotlib \
    jupyter \
    transformers \
    datasets \
    accelerate \
    safetensors

WORKDIR /workspace

VOLUME ["/workspace", "/models"]

EXPOSE 8888

CMD ["python"]
```

Tiến hành build image:

```bash
docker build -t ai-dev -f phases/00-setup-and-tooling/07-docker-for-ai/code/Dockerfile .
```

Lần đầu build sẽ mất khá nhiều thời gian (do phải tải image nền CUDA + PyTorch). Những lần build sau sẽ tận dụng các layer đã lưu bộ nhớ đệm (cache) nên nhanh hơn nhiều.

**Lưu ý cho macOS / Apple Silicon (M1/M2/M3/M4):** Tham số `--platform=linux/amd64` ở dòng `FROM` giúp quá trình build này thành công trên máy Mac. Image nền CUDA cũng có phiên bản arm64 và Docker Desktop sẽ tự động chọn nó trên chip Apple Silicon, nhưng PyTorch chỉ phát hành các gói `cu124` cho kiến trúc x86_64, nên lệnh `pip install torch==2.6.0+cu124` sẽ báo lỗi `No matching distribution found for torch==2.6.0+cu124`. Việc ghim (pin) nền tảng buộc Docker tải image x86_64 và chạy giả lập: quá trình build sẽ chậm hơn và container sẽ không có GPU (dù sao thì máy Mac cũng không có CUDA). Hãy bỏ cờ `--gpus all` khỏi các lệnh `docker run` bên dưới nếu dùng Mac. Để làm việc với GPU trên Apple Silicon, hãy chạy trực tiếp các bài học trên máy với bản build MPS từ Bài 01 và dành image này cho các máy chủ Linux x86_64 có GPU NVIDIA.

Chạy container:

```bash
docker run --rm -it --gpus all \
    -v $(pwd):/workspace \
    -v ~/models:/models \
    ai-dev python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

Chạy Jupyter bên trong container:

```bash
docker run --rm -it --gpus all \
    -v $(pwd):/workspace \
    -v ~/models:/models \
    -p 8888:8888 \
    ai-dev jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

### Bước 5: Gắn kết Volume cho dữ liệu và mô hình

Gắn kết volume (volume mount) là yếu tố sống còn khi làm AI. Nếu không có nó, tệp mô hình nặng 14 GB bạn vừa tải về sẽ biến mất ngay khi container dừng lại.

```bash
# Gắn kết mã nguồn của bạn
-v $(pwd):/workspace

# Gắn kết thư mục dùng chung chứa mô hình
-v ~/models:/models

# Gắn kết các tập dữ liệu
-v ~/datasets:/data
```

Bên trong script huấn luyện, hãy tải mô hình từ đường dẫn đã gắn kết:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("/models/llama-7b")
```

Mô hình nằm trên hệ thống tệp của máy chủ. Bạn có thể build lại container bao nhiêu lần tùy thích mà không bao giờ phải tải lại mô hình.

### Bước 6: Docker Compose cho ứng dụng AI đa dịch vụ

Một ứng dụng RAG thực tế cần một máy chủ suy luận và một cơ sở dữ liệu vector. Docker Compose khởi chạy cả hai chỉ với một câu lệnh.

Xem file `code/docker-compose.yml`:

```yaml
services:
  ai-dev:
    build:
      context: .
      dockerfile: Dockerfile
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    volumes:
      - ../../../:/workspace
      - ~/models:/models
      - ~/datasets:/data
    ports:
      - "8888:8888"
    stdin_open: true
    tty: true
    command: jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root

  qdrant:
    image: qdrant/qdrant:v1.12.5
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  qdrant_data:
```

Khởi động toàn bộ hệ thống:

```bash
cd phases/00-setup-and-tooling/07-docker-for-ai/code
docker compose up -d
```

Giờ đây, container phát triển AI của bạn có thể kết nối tới cơ sở dữ liệu vector tại địa chỉ `http://qdrant:6333` thông qua tên dịch vụ. Docker Compose tự động tạo một mạng dùng chung giữa các container.

Kiểm tra kết nối từ bên trong container AI:

```python
from qdrant_client import QdrantClient

client = QdrantClient(host="qdrant", port=6333)
print(client.get_collections())
```

Dừng toàn bộ hệ thống:

```bash
docker compose down
```

Thêm cờ  `-v` nếu muốn xóa luôn cả volume dữ liệu của qdrant:

```bash
docker compose down -v
```

### Bước 7: Các lệnh Docker hữu ích khi làm AI

```bash
# Liệt kê các container đang chạy
docker ps

# Liệt kê tất cả image và dung lượng của chúng
docker images

# Xóa các image không dùng tới (giải phóng dung lượng ổ cứng)
docker system prune -a

# Kiểm tra mức sử dụng GPU bên trong một container đang chạy
docker exec -it <container_id> nvidia-smi

# Sao chép một tệp từ container ra máy chủ
docker cp <container_id>:/workspace/results.csv ./results.csv

# Xem nhật ký (logs) của container
docker logs -f <container_id>
```

## Ứng dụng thực tế

Giờ bạn đã có một môi trường phát triển AI có tính tái lập cao (reproducible). Trong suốt phần còn lại của khóa học này:

- Dùng `docker compose up` để khởi động đồng thời môi trường phát triển và cơ sở dữ liệu vector
- Gắn kết mã nguồn, mô hình và dữ liệu dưới dạng volume để không bị mất dữ liệu giữa các lần build lại
- Khi một bài học yêu cầu cài thêm gói Python mới, hãy thêm nó vào Dockerfile và build lại
- Chia sẻ Dockerfile cho đồng đội của bạn để họ có được môi trường giống hệt.

### Không có GPU?

Hãy xóa cờ `--gpus all` và khối cấu hình deploy của NVIDIA. Container vẫn hoạt động bình thường cho các bài học chạy trên CPU. PyTorch sẽ tự động phát hiện việc không có CUDA và chuyển sang chạy bằng CPU.

## Bài tập

1. Build Dockerfile và chạy lệnh `python -c "import torch; print(torch.__version__)"` bên trong container
2. Khởi động hệ thống bằng `docker-compose` và kiểm tra xem có truy cập được Qdrant từ container AI tại địa chỉ `http://qdrant:6333/collections` hay không.
3. Thêm thư viện `flask` vào Dockerfile, build lại, và chạy một máy chủ API đơn giản trên cổng 5000 (ánh xạ cổng bằng `-p 5000:5000`)
4. Đo dung lượng của image bằng lệnh `docker images`. Thử đổi base image từ `devel` sang `runtime` rồi so sánh kích thước giữa hai bản.

### Gợi ý

**Bài tập 1.** Build bằng lệnh `docker build -t ai-dev -f phases/00-setup-and-tooling/07-docker-for-ai/code/Dockerfile .` như trong bài học, sau đó chạy lệnh import bên trong `docker run --rm ai-dev`. Trên máy Mac, nhớ bỏ cờ `--gpus all`, như đã hướng dẫn. Container phải in ra phiên bản bắt đầu bằng `2.6.0`.

**Bài tập 2.** Chạy `docker compose up -d` trong thư mục `code/` sau đó mở shell trong dịch vụ `ai-dev` bằng lệnh `docker compose exec ai-dev bash`. Bên trong đó, chạy `curl http://qdrant:6333/collections`; nếu nhận được phản hồi dạng JSON nghĩa là tên dịch vụ đã được phân giải thành công trên mạng compose.

**Bài tập 3.** Thêm dòng `RUN pip install flask` vào Dockerfile, build lại, và khởi động server với tham số `host="0.0.0.0"`, vì một server chỉ gắn với `localhost` bên trong container sẽ không thể truy cập được từ bên ngoài. Mở `http://localhost:5000` trên trình duyệt máy tính để xác nhận việc ánh xạ cổng hoạt động.

**Bài tập 4.** Chạy `docker images ai-dev` và ghi lại thông số ở cột SIZE. Đổi `devel` thành `runtime` ở dòng `FROM`  build với một tên thẻ (tag) mới, rồi so sánh hai mức dung lượng; bản `runtime` sẽ lược bỏ các trình biên dịch và tệp header nên nhẹ hơn đáng kể.

## Thuật ngữ chính

| Thuật ngữ | Cách mọi người hay nói | Bản chất thực sự là gì |
|------|----------------|----------------------|
| Container | "Máy ảo siêu nhẹ" | Một tiến trình cô lập sử dụng nhân của máy chủ, nhưng có hệ thống tệp và mạng riêng |
| Image layer | "Bước được lưu cache" | Mỗi chỉ thị trong Dockerfile tạo ra một lớp (layer). Các lớp không thay đổi sẽ được lưu cache giúp việc build lại diễn ra nhanh chóng |
| NVIDIA Container Toolkit | "GPU trong Docker" | Một hook thời gian chạy (runtime hook) giúp đưa GPU của máy chủ vào bên trong container thông qua cờ `--gpus` |
| Volume mount | "Thư mục dùng chung" | Một thư mục trên máy chủ được ánh xạ vào bên trong container. Các thay đổi vẫn được giữ nguyên sau khi container dừng |
| Base image | "Điểm xuất phát" | Image trong lệnh `FROM` mà Dockerfile của bạn xây dựng đè lên trên. Nó quyết định những gì đã được cài đặt sẵn |
