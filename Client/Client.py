# client.py - Người chơi dùng để kết nối
import socket
import tkinter as tk
from tkinter import messagebox

class CaroClient:
    def __init__(self, host, port):
        self.client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.client.connect((host, port))
        
        # Nhận vai trò từ server
        data = self.client.recv(1024).decode()
        if data.startswith("PLAYER_"):
            self.player = data.split("_")[1]
            print(f"🎮 Bạn là người chơi {self.player}")
        
    def send_move(self, row, col):
        self.client.send(f"{row},{col},{self.player}".encode())
    
    def receive_move(self):
        data = self.client.recv(1024).decode()
        if data:
            return data.split(',')
        return None

# Để chạy client riêng
if __name__ == "__main__":
    HOST = input("Nhập IP server: ")
    PORT = 12345
    
    try:
        client = CaroClient(HOST, PORT)
        print("✅ Kết nối thành công!")
    except:
        print("❌ Không thể kết nối đến server!")