# Báo cáo Day 18

Mã số: 2A202603043
Link fork GitHub: https://github.com/DragVN04/K5-L2L3-Lab-Day18-LeVietLong-2A202603043-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (kiểm tra lại loại GPU bằng `!nvidia-smi`).

## 1. Dữ liệu và rà nhãn

Em rà nhãn 24 ảnh test thật và 30 ảnh train thật đã được YOLO26x gán nhãn sơ bộ. Kết quả sau khi chạy lệnh `labels` như sau:

| Tập dữ liệu | Giữ nguyên | Chỉnh | Thêm | Xóa | Car | Person | Tổng box cuối |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_real | 133 | 3 | 2 | 7 | 104 | 34 | 138 |
| real_train | 158 | 0 | 6 | 19 | 152 | 12 | 164 |
| Tổng | 291 | 3 | 8 | 26 | 256 | 46 | 302 |

Qua quá trình rà nhãn, em đã xử lý các trường hợp nhãn thừa, thiếu nhãn và box cần chỉnh lại. Tổng cộng có 37 thao tác thêm, xóa hoặc chỉnh sửa. Tập train thật có 152 box car nhưng chỉ có 12 box person, cho thấy sự mất cân bằng giữa hai lớp. Khi gặp vật thể nhỏ hoặc bị che khuất, cần kiểm tra phần nhìn thấy và ngưỡng kích thước khoảng 12 × 12 pixel theo quy tắc của lab.

**Bổ sung từ ảnh đã rà:** [Tên ảnh thứ nhất và lỗi thực tế đã sửa]; [Tên ảnh thứ hai và trường hợp khó quyết định, kèm lý do giữ hoặc bỏ nhãn].

## 2. Baseline và domain gap

Domain gap (điểm AP50): 61.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 57.9 | 64.7 | 51.0 | 83.7 |
| synth_only | 33.6 | 39.4 | 27.9 | 95.5 |

Em chạy hai baseline với cùng 400 bước, imgsz 480 và freeze 10. Model synth_only đạt AP50 trên ảnh mô phỏng là 95.5 nhưng trên ảnh thật chỉ đạt 33.6, chênh lệch 61.9 điểm. Điều này cho thấy model học từ dữ liệu CARLA chưa thích nghi tốt với ảnh giao thông thực tế. Ảnh thật có ánh sáng không đồng đều, vùng tối, phản chiếu và kết cấu phức tạp; đây là những khác biệt có thể góp phần gây domain gap. Recall của synth_only trên ảnh thật chỉ đạt 25.4, cho thấy khả năng bỏ sót nhiều vật thể.

**Bổ sung từ `results/synth_only_misses.jpg`:** [Tên ảnh có khung đỏ, lớp vật thể bị bỏ sót và mô tả điều kiện thực tế khiến vật thể khó nhận diện].

## 3. Quá trình thử nghiệm

Em giữ nguyên 400 bước huấn luyện, imgsz 480, freeze 10 và 30 ảnh train thật trong cả bốn lượt để so sánh tác động của số lượng ảnh synthetic và augmentation. Theo các cấu hình đã sử dụng, ảnh synthetic được lấy theo số lượng yêu cầu; chưa có bằng chứng về việc áp dụng bộ lọc loại ảnh riêng. Hai mức số lượng được thử là 200 và 100 ảnh.

- **thu1:** Thêm 200 ảnh synthetic với giả thuyết tăng độ đa dạng dữ liệu sẽ cải thiện nhận diện trên ảnh thật. AP50 tăng từ 57.9 lên 64.2 (+6.3 điểm). Tiếp theo, em giảm số lượng ảnh mô phỏng để kiểm tra ảnh hưởng của tỷ lệ trộn.
- **thu2:** Giảm xuống 100 ảnh synthetic, kỳ vọng tăng tỷ trọng ảnh thật và hạn chế domain gap. Tuy nhiên, AP50 giảm còn 56.8 (-7.4 điểm so với thu1), đặc biệt AP50 person giảm từ 57.0 xuống 43.7. Việc giảm số ảnh mô phỏng có thể làm giảm sự đa dạng của vật thể người, nhưng cần thêm thử nghiệm để xác nhận. Em giữ 100 ảnh synthetic ở lượt sau để đo tác động của lật ngang.
- **thu3:** Bổ sung augmentation đơn giản `fliplr: 0.5`, kỳ vọng tăng đa dạng về hướng và vị trí vật thể. AP50 đạt 58.8 (+2.0 điểm so với thu2), AP50 person tăng từ 43.7 lên 50.9, trong khi AP50 car giảm từ 69.9 xuống 66.7. Em tiếp tục giữ lật ngang và bổ sung Mosaic ở lượt sau.
- **4:** Bổ sung augmentation nâng cao `mosaic: 0.5` và giữ `fliplr: 0.5`. Giả thuyết là ghép ảnh giúp tăng độ đa dạng của bối cảnh và kích thước vật thể. AP50 đạt 65.8 (+7.0 điểm so với thu3), trong đó car đạt 71.3 và person đạt 60.3. Đây là cấu hình có AP50 thật cao nhất nên em chọn để kết luận.

Các ảnh cần đối chiếu sau biến đổi là `results/thu3_batch.jpg` và `results/4_batch.jpg`. Flip ngang cần giữ box tương ứng với vị trí vật thể sau khi lật; Mosaic cần kiểm tra các box ở vùng ghép hoặc vật thể bị cắt. **Bổ sung sau khi xem hai ảnh:** [Nhận xét thực tế về khả năng nhận ra vật thể và độ chính xác của box].

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 57.9 | 64.7 | 51.0 | 53.6 | 74.0 | 83.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.6 | 39.4 | 27.9 | 25.4 | 83.3 | 95.5 |
| 4 | 30+100+0 | 400 | 480 | 10 | 65.8 | 71.3 | 60.3 | 55.1 | 81.7 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 64.2 | 71.3 | 57.0 | 54.3 | 72.1 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 58.8 | 66.7 | 50.9 | 52.9 | 76.8 | 98.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 56.8 | 69.9 | 43.7 | 52.2 | 78.3 | 100.0 |

Em chọn cấu hình `4` (`experiments/4.json`) vì có AP50 thật cao nhất là 65.8, tăng 7.9 điểm so với real_only (57.9). AP50 car tăng 6.6 điểm, AP50 person tăng 9.3 điểm; Recall và Precision cũng tăng lần lượt 1.5 và 7.7 điểm. Kết quả cho thấy việc kết hợp ảnh thật, ảnh mô phỏng và augmentation có tiềm năng cải thiện nhận diện trên ảnh thật. Tuy nhiên, do chỉ sử dụng cùng 24 ảnh thật để so sánh và chọn cấu hình, kết quả có thể phụ thuộc vào tập ảnh này. Cần đánh giá trên tập ảnh thật độc lập và thử thêm seed để xác nhận khả năng tổng quát hóa.
