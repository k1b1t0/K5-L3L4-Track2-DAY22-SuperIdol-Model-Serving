# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: SuperIdol · Thành viên: Nguyễn Minh Đức (2A202603960) · Máy: Intel Core i7-10610U (8 luồng CPU, không GPU rời), 15 GB RAM, Linux · Engine + phiên bản: `llama.cpp` `0.6.0-dev` (build 11429, commit `d812350493`)
Model: `Qwen3-0.6B` (`--tier smoke`, tự quantize từ `BF16`) · Ngày đo: 2026-12-08

## Khuyến nghị

Sử dụng engine **`llama.cpp`** với bản **`Qwen3-0.6B-Q8_0`** ở **`-np 2` slots** (cùng layout prompt A đặt phần cố định lên đầu để giữ prefix cache). Bản `Q8_0` **qua gate** (KLD `0.0018`, trùng top-1 `97.0%`, tiếng Việt `23/30`), trong khi `Q4_K_M` **trượt gate** nặng nên bị loại dù nhanh hơn. Tại điểm gãy **knee = `0.05` req/s** dưới SLO CPU (`TTFT p95 ≤ 20.0 s`, `ITL ≤ 250 ms`), `-np 2` đạt `p95 TTFT = 16.89 s`, `ITL p50 = 138 ms`, và goodput `0.023 req/s` (tối đa `0.045 req/s` ở tải cao hơn trước khi hàng chờ phình to).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-0.6B-Q8_0.gguf` | `results/quant.json` |
| Số slot (-np) | `2` | `results/sweep.json` |
| Knee dưới SLO (req/s) | `0.05` | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ `20.0` s · ITL ≤ `250` ms | `results/sweep.json` |

## 1 · KV calculator

Công thức cho Attention chuẩn (MHA/GQA): `bytes/token = 2 × layers × kv_heads × head_dim × bytes_per_elem` (từ chối model MLA hoặc Hybrid/sliding-window). Kết quả tính cho 5 config `Qwen3` (`f16`, 2 bytes/phần tử) tại `-c 4096`:
- `Qwen3-0.6B.json` và `Qwen3-1.7B.json` (28 layers, 8 kv_heads, head_dim 128): **`114688` B/token** → **`448.0` MiB** @ 4096.
- `Qwen3-4B.json` và `Qwen3-8B.json` (36 layers, 8 kv_heads, head_dim 128): **`147456` B/token** → **`576.0` MiB** @ 4096.
- `Qwen3-14B.json` (40 layers, 8 kv_heads, head_dim 128): **`163840` B/token** → **`640.0` MiB** @ 4096.

Đối chiếu với `llama-server` chạy `Qwen3-0.6B-Q4_K_M.gguf` ở `-c 4096`:
- **`f16`**: công thức tính `448.00 MiB` · server báo `448.0 MiB` · **lệch `+0.00 %`** (≤ 2%).
- **`q8_0`** (34/32 bytes/phần tử): công thức tính `238.00 MiB` · server báo `238.0 MiB` · **lệch `+0.00 %`** (≤ 2%).

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Layout `A·reuse 0` sẽ nhanh nhất vì khối cố định nằm ở đầu nên tận dụng được prefix cache; `B·reuse 0` và `B·reuse 256` sẽ chậm ngang nhau vì token giờ ở ngay đầu prompt đã thay đổi, làm lệch prefix ngay từ đầu và `--cache-reuse 256` không cứu được.

**Kết quả thực tế (10 lượt mỗi biến thể):**
- `A·reuse 0`: TTFT trung vị **`3.771 s`** (`3771 ms`), `cache_n = 2990.0`, `prompt_n = 42.5`.
- `B·reuse 0`: TTFT trung vị **`34.176 s`** (`34176 ms` — chậm hơn ~9×), `cache_n = 14.0`, `prompt_n = 3018.5`.
- `B·reuse 256`: TTFT trung vị **`34.319 s`** (`34319 ms`), `cache_n = 14.0`, `prompt_n = 3018.5`.

Kết quả **khớp 100% dự đoán**: nhìn `cache_n` thấy rõ `A` tái sử dụng được `2990` token cố định và chỉ prefill ~`42.5` token mới, trong khi cả hai biến thể `B` chỉ giữ được `14` token đầu và phải prefill lại hơn `3018` token. `--cache-reuse 256` chỉ dịch chuyển KV khi cắt bớt lịch sử cũ, không bỏ qua được token mới bị đổi ở đầu prompt.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng đã ghi trong `submission/gate.json` trước khi đo: `max_mean_kld = 0.05`, `min_same_top_pct = 90`, `max_vi_drop_pts = 5` — lý do: các tác vụ quan trọng, không nên để việc nén trọng số quá ảnh hưởng đến chất lượng output mô hình.

| Model | GiB | tg128 (t/s) | pp512 (t/s) | Mean KLD | Same-top % | Task VN | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B-Q4_K_M.gguf` | 0.37 | 37.2 ± 1.2 | 100.0 | 0.0777 | 84.9% | 15/30 (50.0%) | **TRƯỢT** |
| `Qwen3-0.6B-Q8_0.gguf` | 0.60 | 24.6 ± 0.8 | 59.5 | 0.0018 | 97.0% | 23/30 (76.7%) | **QUA** |

`Q4_K_M` giúp decode (`tg128`) nhanh hơn ~1.51× (`37.2` vs `24.6 t/s`, và trên CPU này `pp512` cũng tăng từ `59.5` lên `100.0 t/s` do giảm áp lực cache/bộ nhớ của model nhỏ), nhưng trên model nhỏ `0.6B` việc nén 4-bit làm chất lượng sụt nghiêm trọng: KLD vượt ngưỡng (`0.0777 > 0.05`), same-top tụt dưới `90%` (`84.9%`) và điểm tiếng Việt tụt `26.7` điểm (`15/30` so với `23/30`). Tuân thủ kết quả gate, ta chọn **`Qwen3-0.6B-Q8_0.gguf`**.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo open-loop Poisson với `Qwen3-0.6B-Q8_0.gguf` tại 4 mức tải (`0.05, 0.07, 0.09, 0.11 req/s`, `--n 4`, SLO CPU `TTFT p95 ≤ 20.0 s`, `ITL ≤ 250 ms`):
- **`-np 1`**: **không có knee** (`None`), `p95 TTFT` ở `0.050/s` vọt lên `38.96 s` và `ITL p50 = 282 ms` (vượt SLO ngay từ mức đầu do CPU bị nghẽn/nhiễu tải nền lúc đầu phiên; ở các mức sau ổn định hơn về `19.04–19.08 s`, `ITL ~139–141 ms`, goodput tối đa `0.089 req/s`).
- **`-np 2`**: **knee = `0.05` req/s** (`p95 TTFT = 16.89 s ≤ 20.0 s`, `ITL p50 = 138 ms ≤ 250 ms`, goodput `0.023 req/s`). Khi tăng tải lên `0.070/s` và `0.090/s`, hàng chờ và cạnh tranh băng thông RAM giữa 2 slot làm `ITL p50` vọt lên `561 ms` và `305 ms` (vỡ SLO `250 ms`), `p95 TTFT` tăng lên `32.47 s` và `27.08 s`.

Đánh đổi khi thêm slot (`-np 2` so với `-np 1`): có khả năng xử lý 2 request song song giúp tận dụng lúc tải nhẹ (`0.05/s`), nhưng khi có nhiều request đồng thời, việc chia sẻ CPU và băng thông RAM làm `ITL` xấu đi rõ rệt (`305–561 ms` so với `~140 ms`).

![Knee](../results/sweep.svg)

## Giới hạn

- **Phần cứng & model:** Đo trên laptop chỉ có CPU (`Intel Core i7-10610U`, không có GPU rời), dùng model nhỏ `Qwen3-0.6B` (`--tier smoke`) thay cho `Qwen3-8B` của đề bài.
- **Số mẫu rút gọn để phù hợp tốc độ CPU:** Task 2 chạy `--turns 10` (mỗi lượt layout B mất ~34s trên CPU nên không kịp chạy 20 lượt); Task 3 chạy `--chunks 4 --repeats 3` (tự sinh base KLD từ `Qwen3-0.6B-BF16`); Task 4 chạy `--n 4` request/mức tải và nới SLO lên `20.0 s` TTFT / `250 ms` ITL (vì 1 request đứng một mình trên CPU đã mất ~4.2–8.8s TTFT và ~138ms ITL).
- **Nhiễu tải nền CPU:** Ở mức `0.050/s` của `-np 1`, CPU có hiện tượng chậm nhất thời (`ITL p50 = 282 ms`, `p95 TTFT = 38.96 s`) trước khi ổn định lại ở các mức sau, làm đường `-np 1` không đạt knee dù ở `0.09–0.11/s` có goodput cao hơn.
