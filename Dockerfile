# Debian-based slim image. Keep the minor version in sync with the
# interpreter the model artifact was created with.
FROM python:3.13-slim

# Every following instruction runs relative to this directory in the image.
WORKDIR /app

# Copy the dependency list on its own layer first. Docker reuses this
# layer while requirements.txt is unchanged, so editing main.py does not
# trigger a reinstall of scikit-learn.
COPY requirements.txt .

# --no-cache-dir: pip's download cache is dead weight inside an image.
RUN pip install --no-cache-dir -r requirements.txt

# Application code and the trained model artifact.
COPY main.py .
COPY model.joblib .

# Documentation only. EXPOSE publishes nothing by itself;
# the port is published at run time with -p.
EXPOSE 8000

# 0.0.0.0 binds every interface inside the container. Binding to
# 127.0.0.1 would leave the service unreachable from the host.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]