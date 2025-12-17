# server.py - Chạy riêng trên máy chủ
import socket
import threading

HOST = '0.0.0.0'
PORT = 12345

class GameServer:
    def __init__(self):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind((HOST, PORT))
        self.server.listen(2)  # Cho 2 người chơi
        self.clients = []
        self.board = [['' for _ in range(15)] for _ in range(15)]
        self.current_player = 'X'
        
        print(f"🎮 Server Caro đang chạy trên {HOST}:{PORT}")
        print("📢 Địa chỉ công khai cần port forwarding trên router!")
        
    def handle_client(self, conn, addr, player):
        conn.send(f"PLAYER_{player}".encode())
        
        while True:
            try:
                data = conn.recv(1024).decode()
                if not data:
                    break
                    
                # Gửi nước đi cho client kia
                for client in self.clients:
                    if client != conn:
                        client.send(data.encode())
                        
            except:
                break
        
        conn.close()
        
    def run(self):
        while len(self.clients) < 2:
            conn, addr = self.server.accept()
            self.clients.append(conn)
            player = 'X' if len(self.clients) == 1 else 'O'
            print(f"✅ Người chơi {player} kết nối từ {addr}")
            
            threading.Thread(target=self.handle_client, args=(conn, addr, player)).start()

if __name__ == "__main__":
    server = GameServer()
    server.run()