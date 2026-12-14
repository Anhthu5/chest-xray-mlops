# Đưa dự án lên GitHub

Repo public đã được tạo và push tại https://github.com/Anhthu5/chest-xray-mlops. GitHub Actions đã pass kiểm thử và chạy container trên Linux, phát hành image lên GHCR và tạo bản tải công khai tại https://github.com/Anhthu5/chest-xray-mlops/releases/latest.

Mở PowerShell trong thư mục **Chest X-Ray**, nơi có file `README.md` tiếng Anh. Các lệnh bên dưới dùng để cập nhật thay đổi tiếp theo.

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
git commit -m "Update chest X-ray MLOps demo"
git push origin main
```

Remote `origin` đã trỏ đúng repo và branch `main` đã theo dõi `origin/main`. Khi push thay đổi mã nguồn, mở tab **Actions** để theo dõi. Nhà tuyển dụng có thể tải image và checksum từ **Releases** hoặc clone repo để build. Kết quả chi tiết nằm trong `docs/ci-verification.json`.
