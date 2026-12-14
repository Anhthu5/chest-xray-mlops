# Đưa dự án lên GitHub

Tạo một repo public trống tên `chest-xray-mlops`. Mở PowerShell trong thư mục **Chest X-Ray**, nơi có file `README.md` tiếng Anh. Dùng Git để các thư mục ẩn như `.github` và `.dvc` được đưa lên đầy đủ.

Repo đã được tạo tại https://github.com/Anhthu5/chest-xray-mlops. Dùng các lệnh dưới đây để kiểm tra hoặc cập nhật những thay đổi tiếp theo.

Danh sách từng file đã chuẩn bị để push nằm trong `GITHUB_FILES.txt`. Model ONNX khoảng 44,7 MB đã được đưa vào danh sách để nhà tuyển dụng clone repo và chạy API ngay.

## Commit các nhóm sau

| Nhóm | File/thư mục |
| --- | --- |
| Mã nguồn và test | `src/`, `scripts/`, `tests/`, `configs/`, `pyproject.toml`, `requirements-*.txt` |
| Docker và CI/CD | `Dockerfile`, `compose.demo.yml`, `.dockerignore`, `.github/workflows/ci-cd.yml`, `.env.example` |
| Model chạy ngay | `release/model.onnx` và `release/manifest.json`. Hai file đi chung để CI và API đối chiếu checksum. |
| DVC | `data/pneumoniamnist_128.npz.dvc`, cấu hình Git trong `.dvc/`, và `.dvcignore` |
| Tài liệu và kết quả | `README.md`, `GITHUB_UPLOAD.md`, `docs/`, `.gitignore`, `.gitattributes` |

File dataset `.npz`, model rollback cục bộ, checkpoint `.pt`, cache DVC, cơ sở dữ liệu MLflow, log, môi trường ảo và `.env` đã được đưa vào danh sách bỏ qua. Dùng `git add --dry-run .` để kiểm trước khi thêm.

```powershell
git status --short
git add --dry-run .
git add .
git diff --cached --name-only
git commit -m "Ship chest X-ray MLOps demo"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/chest-xray-mlops.git
git push -u origin main
```

Nếu repo local đã có remote `origin`, dùng `git remote -v` để kiểm và chỉ cập nhật nó nếu URL hiện tại chưa đúng. Khi push xong, mở tab **Actions** và đợi workflow xanh. Mở **Packages**, kiểm image/digest và bật public cho package nếu muốn reviewer pull trực tiếp. Trong CV, dùng link repo public. Trong README hoặc email, có thể thêm link run Actions thành công để người xem tìm được bằng chứng build và smoke test.
