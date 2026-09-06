FROM golang:1.27-bookworm AS builder

RUN apt-get update && apt-get install -y gcc libc6-dev libsqlite3-dev ca-certificates

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .

RUN CGO_ENABLED=1 GOOS=linux go build \
    -ldflags="-s -w -extldflags '-static'" \
    -o /app/abspitch .

FROM scratch

COPY --from=builder /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/
COPY --from=builder /app/abspitch /abspitch

VOLUME ["/data"]

EXPOSE 8100

ENTRYPOINT ["/abspitch"]
CMD ["--host", "0.0.0.0", "--port", "8100", "--db", "/data/abspitch.db"]
