import socket

HOST = input("Nhập IP của server: ")  # Ví dụ: 192.168.1.10
PORT = 12345

client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client.connect((HOST, PORT))
print("✅ Đã kết nối đến server!")

while True:
    move = input("👉 Nước đi của bạn (ví dụ 3,4): ")
    client.send(move.encode())

    data = client.recv(1024).decode()
    if not data:
        break
    print(f"👤 Server đi: {data}")

client.close()

