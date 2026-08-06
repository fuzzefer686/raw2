# UAV SWIPT-NOMA Trajectory Optimization

Repository MATLAB này là phiên bản mở rộng của bài báo *Flight to Efficiency: Trajectory Optimization in SWIPT-Enabled UAV-Assisted NOMA for Future Wireless Networks*.

Mã nguồn mô phỏng liên kết BS-to-UAV uplink NOMA, thu năng lượng SWIPT tại UAV, và UAV-to-ground-user downlink NOMA. Các phiên bản mới mở rộng bài báo bằng cách tối ưu đồng thời quỹ đạo UAV, hệ số cấp công suất NOMA và vị trí BS; đồng thời so sánh PSO, IPSO, GA và Firefly Algorithm.

## Cấu trúc thư mục

```text
.
├── setup_project.m             Thiết lập MATLAB path
├── run_experiment.m            Chạy script bằng đường dẫn tương đối
├── scripts/
│   ├── main/                   Các thế hệ mô phỏng chính V4-V8
│   ├── benchmarks/             Batch test và so sánh thuật toán
│   └── legacy/                 Các thí nghiệm kênh/NOMA/SWIPT ban đầu
├── src/
│   ├── models/                 Power allocation và achievable-rate
│   ├── evaluators/             Giải mã particle và tính fitness
│   ├── optimizers/
│   │   ├── pso/                PSO quỹ đạo, Joint PSO và BS-only PSO
│   │   ├── ipso/               Improved PSO có adaptive mutation
│   │   ├── ga/                 Genetic Algorithm
│   │   ├── fa/                 Firefly Algorithm
│   │   └── postprocessing/     Alpha polishing
│   └── legacy/stepwise/        PSO tối ưu từng bước của mã cũ
├── assets/figures/              Hình kết quả có sẵn
└── archive/
    ├── autosave/                Bản .asv của MATLAB
    └── incomplete/              File thử nghiệm chưa hoàn chỉnh
```

`archive/` không được thêm vào MATLAB path, nhằm tránh các hàm trùng tên hoặc phụ thuộc đã bị xóa.

## Cách chạy

Mở MATLAB tại thư mục gốc repository, sau đó dùng một trong hai cách:

```matlab
setup_project;
run('scripts/main/maincodeV4_BSOnly_Baseline.m');
```

hoặc:

```matlab
run_experiment('main/maincodeV4_BSOnly_Baseline.m');
```

Một số entry point quan trọng:

| Script | Nội dung |
|---|---|
| `main/maincodeV4_BSOnly_Baseline.m` | Đường bay thẳng; so sánh BS cố định, tối ưu Y và tối ưu X-Y |
| `main/maincodeV4_BS_Joint.m` | Joint quỹ đạo-alpha, sau đó tối ưu thêm vị trí BS |
| `main/maincodeV4_testJoint.m` | Baseline, PSO, FA-fast và Joint PSO |
| `main/maincodeV5_IPSO.m` | Thêm IPSO vào Full Joint+BS |
| `main/maincodeV6_GA_IPSO.m` | So sánh PSO, IPSO và GA |
| `main/maincodeV7.m` | Fairness, cùng seed PSO-IPSO và alpha polishing |
| `main/maincodev8nUser.m` | Phiên bản N-user mới nhất; mặc định 5 users |
| `benchmarks/batch_v8_10seeds_full_pso_ipso.m` | Chạy nhiều seed và tổng hợp thống kê PSO-IPSO |
| `benchmarks/compareFA.m` | So sánh FA chuẩn với FA-fast |

`maincodev8nUser.m` mặc định dùng 400 particle và 3000 iteration cho cả PSO và IPSO, nên có thể chạy rất lâu. Khi kiểm tra luồng chương trình, nên giảm xuống khoảng 30-50 particle và 50-100 iteration.

## Luồng tính toán chính

```text
main script
  -> tạo struct sim
  -> optimizer sinh/cập nhật particle
  -> evaluator giải mã quỹ đạo, alpha và vị trí BS
  -> mô hình path loss + Rician fading
  -> SWIPT harvested energy và UAV transmit power
  -> NOMA/SIC achievable rate
  -> max-min/mean/fairness/smoothness fitness
  -> cập nhật nghiệm tốt nhất và vẽ kết quả
```

Các evaluator quan trọng:

- `evaluateTrajectory_SWIPT_clean`: chỉ tối ưu quỹ đạo; alpha theo channel gain.
- `evaluateTrajectory_JointSWIPT_clean`: tối ưu quỹ đạo và alpha.
- `evaluateTrajectory_JointBS_SWIPT_clean`: tối ưu quỹ đạo, alpha và tọa độ X-Y của BS.
- `evaluateBSOnly_BaselineSWIPT_clean`: giữ đường bay thẳng và chỉ tối ưu BS.

## Khác biệt chính với bài báo

- Bài báo dùng môi trường 2000 x 2000 x 320 m; các main script mới dùng 300 x 300 x 60 m.
- Bài báo dùng 3 GU và 3 BS; V8 mặc định dùng 5 GU và 3 BS.
- Bài báo tối ưu max-min rate; code mới bổ sung mean-rate, Jain fairness và smoothness penalty.
- Bài báo giữ BS cố định; các phiên bản Full Joint cho phép mỗi BS dịch chuyển trong một vùng giới hạn.
- Tham số SWIPT trong bài báo là 0.7/0.7; các main script mới dùng 0.9/0.9.
- Bài báo dùng reference channel gain -50 dB; pipeline mới dùng -30 dB.

Do đó kết quả của V7/V8 nên được xem là kết quả của mô hình mở rộng, không phải tái tạo trực tiếp các đồ thị trong bài báo.

## File lưu trữ và hạn chế đã biết

`archive/incomplete/` chứa:

- Hai objective fractional có tên hàm không khớp tên file.
- `optimizeTrajectory_JointFA_SWIPT_clean.m`, hiện vẫn chứa logic Joint PSO thay vì Joint FA hoàn chỉnh.
- `compare_stepsVSglobal.m`, phụ thuộc `optimizeBSPosition_JointSWIPT_clean`, hàm không còn trong repository.

Các script trong `scripts/legacy/` là mã khảo sát ban đầu. Một số file còn công thức thử nghiệm, đoạn chưa hoàn thiện hoặc lời gọi hàm theo giao diện cũ; chúng hữu ích để hiểu quá trình phát triển nhưng không nên dùng làm pipeline kết quả chính.

## Phụ thuộc

- MATLAB.
- Các script BER/QPSK cũ có thể cần Communications Toolbox (`comm.QPSKModulator`, `comm.QPSKDemodulator`, `biterr`).
- PSO, IPSO, GA và FA trong repository được cài đặt thủ công, không phụ thuộc Global Optimization Toolbox.
# raw2
# raw2
