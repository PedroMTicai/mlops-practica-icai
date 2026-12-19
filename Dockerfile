# Imagen base de Python 3.11
FROM python:3.11-slim

# Directorio de trabajo dentro del contenedor
WORKDIR /app

# Primero requirements (así Docker cachea esta capa si no cambian)
RUN pip install --no-cache-dir --upgrade pip setuptools wheel
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Código de la API y modelo
COPY app.py .
COPY model.pkl .

EXPOSE 5000

CMD ["python", "app.py"]
