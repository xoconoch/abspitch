FROM golang:1.27-bookworm AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y gcc g++ libc6-dev libsqlite3-dev && rm -rf /var/lib/apt/lists/*

COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN CGO_ENABLED=1 GOOS=linux go build -ldflags="-s -w" -o /app/abspitch .

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y ca-certificates libsqlite3-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /app/abspitch /usr/local/bin/abspitch

RUN mkdir -p /data

EXPOSE 8100

CMD ["abspitch", "--host", "0.0.0.0", "--port", "8100", "--db", "/data/abspitch.db"]
