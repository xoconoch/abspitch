FROM python:3.11-slim

WORKDIR /app

# Copy project files
COPY pyproject.toml /app/
COPY abspitch /app/abspitch

# Install the package and its dependencies
RUN pip install --no-cache-dir .

# Create a directory for persistent SQLite database
RUN mkdir /data

EXPOSE 8100

CMD ["abspitch", "--host", "0.0.0.0", "--port", "8100", "--db", "/data/abspitch.db"]
