import tkinter as tk
from tkinter import ttk, messagebox
import socket
import threading
import time
import pygame
import os
import random
import json
import math
from datetime import datetime

# ================== CẤU HÌNH ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BOARD_SIZE = 15
CELL_SIZE = 45
PADDING = 20
WINDOW_SIZE = BOARD_SIZE * CELL_SIZE + PADDING * 2
PORT = 12345
PROTOCOL_VERSION = "1.0"

# Theme màu đẹp
COLORS = {
    'bg': '#1a1a2e',
    'board': '#16213e',
    'line': '#0f3460',
    'cell_hover': '#2d4263',
    'cell_last': '#533483',
    'x_color': '#e94560',
    'o_color': '#00d9ff',
    'highlight': '#ffd700',
    'text': '#eee',
    'btn': '#533483',
    'btn_hover': '#6a4c93',
    'online_connected': '#00ff00',
    'online_waiting': '#ff9900',
    'online_disconnected': '#ff3333',
    'ai_thinking': '#ffff00',
    'debug': '#00ff00'
}
# =============================================

class CaroAI:
    """Lớp AI với đầy đủ thuật toán: Heuristic, Manhattan, Alpha-Beta, Minimax"""
    
    def __init__(self, difficulty='Vừa', player='O'):
        self.difficulty = difficulty
        self.ai_player = player
        self.human_player = 'X' if player == 'O' else 'O'
        self.nodes_evaluated = 0
        self.pruned_count = 0
        self.transposition_table = {}  # Bảng chuyển vị để tối ưu
        
        # Pattern weights cho heuristic
        self.pattern_weights = {
            'FIVE': 1000000,      # 5 liên tiếp - thắng
            'OPEN_FOUR': 5000,    # 4 mở 2 đầu
            'HALF_OPEN_FOUR': 2000, # 4 bị chặn 1 đầu
            'OPEN_THREE': 800,    # 3 mở 2 đầu
            'HALF_OPEN_THREE': 300, # 3 bị chặn 1 đầu
            'OPEN_TWO': 100,      # 2 mở 2 đầu
            'HALF_OPEN_TWO': 30,  # 2 bị chặn 1 đầu
        }
    
    def get_move(self, board, last_move=None):
        """Lấy nước đi tốt nhất"""
        self.nodes_evaluated = 0
        self.pruned_count = 0
        
        if self.difficulty == 'Dễ':
            return self.get_easy_move(board)
        elif self.difficulty == 'Vừa':
            return self.get_medium_move(board, last_move)
        else:  # Khó
            return self.get_hard_move(board, last_move)
    
    def get_easy_move(self, board):
        """Độ khó Dễ - Heuristic cơ bản + Random có trọng số"""
        # 1. Ưu tiên thắng ngay
        win_move = self.find_winning_move(board, self.ai_player)
        if win_move:
            return win_move
        
        # 2. Ưu tiên chặn đối thủ thắng
        block_move = self.find_winning_move(board, self.human_player)
        if block_move:
            return block_move
        
        # 3. Heuristic với Manhattan distance và pattern đơn giản
        return self.heuristic_move_simple(board)
    
    def get_medium_move(self, board, last_move=None):
        """Độ khó Vừa - Minimax depth 2 + Alpha-Beta Pruning"""
        # Kiểm tra nước đi bắt buộc
        win_move = self.find_winning_move(board, self.ai_player)
        if win_move:
            return win_move
            
        block_move = self.find_winning_move(board, self.human_player)
        if block_move:
            return block_move
        
        # Minimax với depth 2
        depth = 2
        best_move = None
        best_score = float('-inf')
        alpha = float('-inf')
        beta = float('inf')
        
        candidates = self.get_candidate_moves(board, 12)
        
        for move in candidates:
            row, col = move
            board[row][col] = self.ai_player
            score = self.minimax_alpha_beta(board, depth-1, alpha, beta, False, move)
            board[row][col] = ''
            
            if score > best_score:
                best_score = score
                best_move = move
            
            alpha = max(alpha, score)
        
        return best_move if best_move else self.heuristic_move_advanced(board)
    
    def get_hard_move(self, board, last_move=None):
        """Độ khó Khó - Minimax depth 4 + Alpha-Beta + Heuristic mạnh"""
        # Kiểm tra nước đi bắt buộc
        win_move = self.find_winning_move(board, self.ai_player)
        if win_move:
            return win_move
            
        block_move = self.find_winning_move(board, self.human_player)
        if block_move:
            return block_move
        
        # Minimax với depth 4 và Alpha-Beta pruning
        depth = 4
        best_move = None
        best_score = float('-inf')
        alpha = float('-inf')
        beta = float('inf')
        
        candidates = self.get_candidate_moves(board, 15)
        
        for move in candidates:
            row, col = move
            board[row][col] = self.ai_player
            score = self.minimax_alpha_beta(board, depth-1, alpha, beta, False, move)
            board[row][col] = ''
            
            if score > best_score:
                best_score = score
                best_move = move
            
            alpha = max(alpha, score)
        
        return best_move if best_move else self.heuristic_move_advanced(board)
    
    def minimax_alpha_beta(self, board, depth, alpha, beta, maximizing, last_move=None):
        """Minimax với Alpha-Beta Pruning"""
        self.nodes_evaluated += 1
        
        # Kiểm tra terminal state
        if last_move:
            row, col = last_move
            player = board[row][col]
            if self.check_win(board, row, col, player):
                if player == self.ai_player:
                    return 1000000 - depth * 100  # Thắng sớm được điểm cao hơn
                else:
                    return -1000000 + depth * 100  # Thua muộn được điểm cao hơn
        
        if depth == 0:
            return self.evaluate_board_advanced(board)
        
        # Tạo hash cho board state để dùng transposition table
        board_hash = self.get_board_hash(board)
        if board_hash in self.transposition_table:
            depth_stored, score = self.transposition_table[board_hash]
            if depth_stored >= depth:
                return score
        
        if maximizing:
            max_eval = float('-inf')
            candidates = self.get_candidate_moves(board, 10)
            
            for move in candidates:
                row, col = move
                board[row][col] = self.ai_player
                eval_score = self.minimax_alpha_beta(board, depth-1, alpha, beta, False, move)
                board[row][col] = ''
                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)
                
                # Alpha-Beta Pruning
                if beta <= alpha:
                    self.pruned_count += 1
                    break
            
            # Lưu vào transposition table
            self.transposition_table[board_hash] = (depth, max_eval)
            return max_eval
        else:
            min_eval = float('inf')
            candidates = self.get_candidate_moves(board, 10)
            
            for move in candidates:
                row, col = move
                board[row][col] = self.human_player
                eval_score = self.minimax_alpha_beta(board, depth-1, alpha, beta, True, move)
                board[row][col] = ''
                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)
                
                # Alpha-Beta Pruning
                if beta <= alpha:
                    self.pruned_count += 1
                    break
            
            # Lưu vào transposition table
            self.transposition_table[board_hash] = (depth, min_eval)
            return min_eval
    
    def evaluate_board_advanced(self, board):
        """Đánh giá bàn cờ với heuristic mạnh"""
        score = 0
        
        # 1. Pattern-based evaluation (quan trọng nhất)
        pattern_score = self.evaluate_patterns(board)
        score += pattern_score
        
        # 2. Center control với Manhattan distance
        center_score = self.evaluate_center_control(board)
        score += center_score
        
        # 3. Mobility (số nước đi có thể)
        mobility_score = self.evaluate_mobility(board)
        score += mobility_score * 0.1
        
        # 4. Threat detection (phát hiện đe dọa)
        threat_score = self.evaluate_threats(board)
        score += threat_score
        
        return score
    
    def evaluate_patterns(self, board):
        """Đánh giá patterns trên bàn cờ"""
        score = 0
        
        # Kiểm tra tất cả các dòng 5 ô liên tiếp
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                # Kiểm tra 4 hướng
                for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
                    if r + dr*4 < BOARD_SIZE and c + dc*4 < BOARD_SIZE:
                        line = []
                        for i in range(5):
                            cell_r = r + dr*i
                            cell_c = c + dc*i
                            line.append(board[cell_r][cell_c])
                        
                        # Đánh giá line cho cả AI và người chơi
                        ai_score = self.evaluate_line_pattern(line, self.ai_player)
                        human_score = self.evaluate_line_pattern(line, self.human_player)
                        
                        score += ai_score
                        score -= human_score * 1.2  # Phòng thủ quan trọng hơn
        
        return score
    
    def evaluate_line_pattern(self, line, player):
        """Đánh giá 1 dòng 5 ô cho 1 người chơi"""
        score = 0
        symbol = 'X' if player == 'X' else 'O'
        opponent = 'X' if player == 'O' else 'O'
        
        # Đếm số quân và khoảng trống
        count = line.count(symbol)
        empty = line.count('')
        
        if count == 5:
            return self.pattern_weights['FIVE']
        elif count == 4:
            if empty == 1:
                # Kiểm tra xem có mở 2 đầu không
                if line[0] == '' or line[-1] == '':
                    return self.pattern_weights['OPEN_FOUR']
                else:
                    return self.pattern_weights['HALF_OPEN_FOUR']
        elif count == 3:
            if empty == 2:
                patterns_open_three = [
                    ['', symbol, symbol, symbol, ''],
                    [symbol, '', symbol, symbol, ''],
                    [symbol, symbol, '', symbol, '']
                ]
                if any(line == pattern for pattern in patterns_open_three):
                    return self.pattern_weights['OPEN_THREE']
                else:
                    return self.pattern_weights['HALF_OPEN_THREE']
        elif count == 2:
            if empty == 3:
                patterns_open_two = [
                    ['', '', symbol, symbol, ''],
                    ['', symbol, '', symbol, ''],
                    ['', symbol, symbol, '', ''],
                    [symbol, '', '', symbol, ''],
                    [symbol, '', symbol, '', ''],
                    [symbol, symbol, '', '', '']
                ]
                if any(line == pattern for pattern in patterns_open_two):
                    return self.pattern_weights['OPEN_TWO']
                else:
                    return self.pattern_weights['HALF_OPEN_TWO']
        
        return 0
    
    def evaluate_center_control(self, board):
        """Đánh giá kiểm soát trung tâm với Manhattan distance"""
        score = 0
        center = BOARD_SIZE // 2
        
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if board[r][c] == self.ai_player:
                    # Manhattan distance
                    manhattan_dist = abs(r - center) + abs(c - center)
                    # Euclidean distance
                    euclidean_dist = math.sqrt((r - center)**2 + (c - center)**2)
                    
                    # Kết hợp cả 2 khoảng cách
                    position_value = 100 / (manhattan_dist + 1) + 50 / (euclidean_dist + 1)
                    score += position_value
                elif board[r][c] == self.human_player:
                    manhattan_dist = abs(r - center) + abs(c - center)
                    euclidean_dist = math.sqrt((r - center)**2 + (c - center)**2)
                    position_value = 100 / (manhattan_dist + 1) + 50 / (euclidean_dist + 1)
                    score -= position_value
        
        return score
    
    def evaluate_mobility(self, board):
        """Đánh giá mobility (số nước đi có thể)"""
        ai_moves = len(self.get_candidate_moves(board, 100))
        human_moves = len([(r,c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE) 
                          if board[r][c] == '' and self.has_neighbor(board, r, c)])
        
        return (ai_moves - human_moves) * 10
    
    def evaluate_threats(self, board):
        """Đánh giá các mối đe dọa"""
        score = 0
        
        # Kiểm tra fork (tạo nhiều đe dọa cùng lúc)
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if board[r][c] == '':
                    # Kiểm tra đe dọa cho AI
                    board[r][c] = self.ai_player
                    ai_threats = self.count_threats(board, self.ai_player, r, c)
                    board[r][c] = ''
                    
                    if ai_threats >= 2:
                        score += 2000  # Fork bonus
                    
                    # Kiểm tra đe dọa của đối thủ
                    board[r][c] = self.human_player
                    human_threats = self.count_threats(board, self.human_player, r, c)
                    board[r][c] = ''
                    
                    if human_threats >= 2:
                        score -= 2500  # Chặn fork của đối thủ
        
        return score
    
    def count_threats(self, board, player, row, col):
        """Đếm số đe dọa từ 1 nước đi"""
        threats = 0
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            # Kiểm tra cả 2 chiều
            count = 1
            
            # Chiều thuận
            for i in range(1, 5):
                r, c = row + dr*i, col + dc*i
                if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r][c] == player:
                    count += 1
                else:
                    break
            
            # Chiều nghịch
            for i in range(1, 5):
                r, c = row - dr*i, col - dc*i
                if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r][c] == player:
                    count += 1
                else:
                    break
            
            if count >= 4:
                # Kiểm tra xem có open không
                end1_r, end1_c = row + dr*5, col + dc*5
                end2_r, end2_c = row - dr*5, col - dc*5
                
                open_ends = 0
                if 0 <= end1_r < BOARD_SIZE and 0 <= end1_c < BOARD_SIZE and board[end1_r][end1_c] == '':
                    open_ends += 1
                if 0 <= end2_r < BOARD_SIZE and 0 <= end2_c < BOARD_SIZE and board[end2_r][end2_c] == '':
                    open_ends += 1
                
                if open_ends > 0:
                    threats += 1
        
        return threats
    
    def heuristic_move_simple(self, board):
        """Nước đi heuristic đơn giản"""
        candidates = self.get_candidate_moves(board, 10)
        
        if not candidates:
            center = BOARD_SIZE // 2
            if board[center][center] == '':
                return (center, center)
            return None
        
        # Đánh giá từng nước đi
        best_score = float('-inf')
        best_move = candidates[0]
        
        for r, c in candidates:
            score = 0
            
            # 1. Center với Manhattan
            center = BOARD_SIZE // 2
            manhattan_dist = abs(r - center) + abs(c - center)
            score += 200 / (manhattan_dist + 1)
            
            # 2. Euclidean distance
            euclidean_dist = math.sqrt((r - center)**2 + (c - center)**2)
            score += 100 / (euclidean_dist + 1)
            
            # 3. Có neighbor
            if self.has_neighbor(board, r, c):
                score += 150
            
            # 4. Block opponent's potential
            board[r][c] = self.human_player
            if self.check_win(board, r, c, self.human_player):
                board[r][c] = ''
                return (r, c)  # Ưu tiên cao nhất: chặn thắng
            
            # 5. Tạo đe dọa
            board[r][c] = self.ai_player
            if self.check_win(board, r, c, self.ai_player):
                board[r][c] = ''
                return (r, c)  # Ưu tiên cao: thắng ngay
            
            board[r][c] = ''
            
            if score > best_score:
                best_score = score
                best_move = (r, c)
        
        return best_move
    
    def heuristic_move_advanced(self, board):
        """Nước đi heuristic nâng cao"""
        candidates = self.get_candidate_moves(board, 15)
        
        if not candidates:
            center = BOARD_SIZE // 2
            return (center, center)
        
        best_score = float('-inf')
        best_move = candidates[0]
        
        for r, c in candidates:
            score = self.evaluate_move(board, r, c)
            
            if score > best_score:
                best_score = score
                best_move = (r, c)
        
        return best_move
    
    def evaluate_move(self, board, row, col):
        """Đánh giá 1 nước đi cụ thể"""
        score = 0
        
        # 1. Center control với Manhattan và Euclidean
        center = BOARD_SIZE // 2
        manhattan = abs(row - center) + abs(col - center)
        euclidean = math.sqrt((row - center)**2 + (col - center)**2)
        score += 300 / (manhattan + 1) + 150 / (euclidean + 1)
        
        # 2. Neighbor influence
        neighbor_score = 0
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    if board[nr][nc] == self.ai_player:
                        neighbor_score += 40
                    elif board[nr][nc] == self.human_player:
                        neighbor_score += 35  # Gần đối thủ cũng có giá trị
        
        score += neighbor_score
        
        # 3. Pattern potential
        board[row][col] = self.ai_player
        pattern_potential = self.evaluate_position_potential(board, row, col, self.ai_player)
        board[row][col] = ''
        score += pattern_potential * 20
        
        # 4. Block opponent potential
        board[row][col] = self.human_player
        opponent_potential = self.evaluate_position_potential(board, row, col, self.human_player)
        board[row][col] = ''
        score -= opponent_potential * 25  # Chặn đối thủ quan trọng hơn
        
        return score
    
    def evaluate_position_potential(self, board, row, col, player):
        """Đánh giá tiềm năng của 1 vị trí cho 1 người chơi"""
        potential = 0
        
        for dr, dc in [(1,0), (0,1), (1,1), (1,-1)]:
            # Kiểm tra 9 ô liên tiếp
            line = ''
            for i in range(-4, 5):
                r = row + dr * i
                c = col + dc * i
                if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
                    if board[r][c] == player:
                        line += 'X' if player == 'X' else 'O'
                    elif board[r][c] == '':
                        line += '_'
                    else:
                        line += '#'
                else:
                    line += '#'
            
            # Tìm pattern
            if player == self.ai_player:
                patterns = {
                    'XXXXX': 10000,
                    '_XXXX_': 5000,
                    '_XXX_': 1000,
                    '_XX_': 100,
                    '_X_X_': 80,
                    '__XX__': 60,
                }
            else:
                patterns = {
                    'OOOOO': 10000,
                    '_OOOO_': 5000,
                    '_OOO_': 1000,
                    '_OO_': 100,
                    '_O_O_': 80,
                    '__OO__': 60,
                }
            
            for pattern, value in patterns.items():
                if pattern in line:
                    potential += value
        
        return potential
    
    def get_candidate_moves(self, board, limit=15):
        """Lấy các nước đi tiềm năng với A* heuristic"""
        candidates = []
        center = BOARD_SIZE // 2
        
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if board[r][c] == '' and self.has_neighbor(board, r, c):
                    # Tính heuristic score
                    score = self.calculate_move_score(board, r, c)
                    candidates.append((score, r, c))
        
        # Sắp xếp theo score
        candidates.sort(reverse=True, key=lambda x: x[0])
        
        # Giới hạn số lượng
        limited = [(r, c) for _, r, c in candidates[:limit]]
        
        # Nếu không có candidate, chọn trung tâm
        if not limited:
            if board[center][center] == '':
                return [(center, center)]
            else:
                # Tìm ô trống bất kỳ
                empty_cells = [(r,c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE) 
                              if board[r][c] == '']
                if empty_cells:
                    return [empty_cells[0]]
        
        return limited
    
    def calculate_move_score(self, board, row, col):
        """Tính heuristic score cho 1 nước đi"""
        score = 0
        
        # 1. Manhattan distance to center
        center = BOARD_SIZE // 2
        manhattan = abs(row - center) + abs(col - center)
        score += 500 / (manhattan + 1)
        
        # 2. Euclidean distance
        euclidean = math.sqrt((row - center)**2 + (col - center)**2)
        score += 300 / (euclidean + 1)
        
        # 3. Neighbor influence
        neighbor_bonus = 0
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    if board[nr][nc] == self.ai_player:
                        neighbor_bonus += 50
                    elif board[nr][nc] == self.human_player:
                        neighbor_bonus += 40
        
        score += neighbor_bonus
        
        # 4. Immediate threats
        # Kiểm tra thắng ngay
        board[row][col] = self.ai_player
        if self.check_win(board, row, col, self.ai_player):
            score += 100000
        board[row][col] = ''
        
        # Kiểm tra chặn đối thủ
        board[row][col] = self.human_player
        if self.check_win(board, row, col, self.human_player):
            score += 80000
        board[row][col] = ''
        
        return score
    
    def has_neighbor(self, board, row, col, distance=2):
        """Kiểm tra ô có láng giềng"""
        for dr in range(-distance, distance+1):
            for dc in range(-distance, distance+1):
                if dr == 0 and dc == 0:
                    continue
                r, c = row + dr, col + dc
                if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
                    if board[r][c] != '':
                        return True
        return False
    
    def find_winning_move(self, board, player):
        """Tìm nước đi thắng ngay lập tức"""
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if board[r][c] == '':
                    board[r][c] = player
                    if self.check_win(board, r, c, player):
                        board[r][c] = ''
                        return (r, c)
                    board[r][c] = ''
        return None
    
    def check_win(self, board, row, col, player):
        """Kiểm tra thắng"""
        def count(dx, dy):
            cnt = 1
            for d in (1, -1):
                i = 1
                while True:
                    r = row + dy * d * i
                    c = col + dx * d * i
                    if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r][c] == player:
                        cnt += 1
                        i += 1
                    else:
                        break
            return cnt

        return any(count(dx, dy) >= 5 for dx, dy in [(1,0),(0,1),(1,1),(1,-1)])
    
    def get_board_hash(self, board):
        """Tạo hash cho board state"""
        return str(board)

# ============== PHẦN CÒN LẠI GIỮ NGUYÊN ==============

class GameProtocol:
    """Lớp xử lý giao thức truyền thông"""
    
    @staticmethod
    def create_move_message(row, col, player, move_number):
        message = {
            'type': 'MOVE',
            'version': PROTOCOL_VERSION,
            'timestamp': datetime.now().isoformat(),
            'data': {
                'row': row,
                'col': col,
                'player': player,
                'move_number': move_number
            }
        }
        return json.dumps(message)
    
    @staticmethod
    def create_chat_message(text, sender):
        message = {
            'type': 'CHAT',
            'version': PROTOCOL_VERSION,
            'timestamp': datetime.now().isoformat(),
            'data': {
                'text': text,
                'sender': sender
            }
        }
        return json.dumps(message)
    
    @staticmethod
    def create_game_result_message(winner, reason):
        message = {
            'type': 'GAME_RESULT',
            'version': PROTOCOL_VERSION,
            'timestamp': datetime.now().isoformat(),
            'data': {
                'winner': winner,
                'reason': reason,
                'draw': winner == 'DRAW'
            }
        }
        return json.dumps(message)
    
    @staticmethod
    def parse_message(data):
        try:
            return json.loads(data)
        except:
            return None

class NetworkManager:
    """Quản lý kết nối mạng"""
    
    def __init__(self, game_instance):
        self.game = game_instance
        self.socket = None
        self.listening = False
        self.connected = False
        self.player_id = None
        
    def start_server(self, ip, port):
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind(('0.0.0.0', port))
            self.socket.listen(1)
            
            self.player_id = 'X'
            
            threading.Thread(target=self.accept_connection, daemon=True).start()
            return True
            
        except Exception as e:
            print(f"Server error: {e}")
            return False
    
    def connect_to_server(self, ip, port):
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(5)
            self.socket.connect((ip, port))
            
            self.player_id = 'O'
            self.connected = True
            
            threading.Thread(target=self.listen_for_messages, daemon=True).start()
            return True
            
        except Exception as e:
            print(f"Connection error: {e}")
            return False
    
    def accept_connection(self):
        try:
            conn, addr = self.socket.accept()
            self.socket = conn
            self.connected = True
            
            threading.Thread(target=self.listen_for_messages, daemon=True).start()
            
        except Exception as e:
            print(f"Accept error: {e}")
    
    def listen_for_messages(self):
        self.listening = True
        
        while self.listening and self.connected:
            try:
                data = self.socket.recv(4096)
                if not data:
                    break
                
                message = GameProtocol.parse_message(data.decode('utf-8'))
                if message:
                    self.handle_message(message)
                    
            except Exception as e:
                print(f"Listen error: {e}")
                break
        
        self.listening = False
        self.connected = False
        self.game.on_connection_lost()
    
    def handle_message(self, message):
        msg_type = message.get('type')
        
        if msg_type == 'MOVE':
            data = message['data']
            self.game.handle_opponent_move(data['row'], data['col'], data['player'])
            
        elif msg_type == 'CHAT':
            data = message['data']
            self.game.show_chat_message(data['text'], data['sender'])
            
        elif msg_type == 'GAME_RESULT':
            data = message['data']
            self.game.handle_game_result(data['winner'], data['reason'], data.get('draw', False))
    
    def send_message(self, message_str):
        if not self.connected or not self.socket:
            return False
        
        try:
            self.socket.sendall(message_str.encode('utf-8'))
            return True
            
        except Exception as e:
            print(f"Send error: {e}")
            return False
    
    def send_move(self, row, col, player, move_number):
        message = GameProtocol.create_move_message(row, col, player, move_number)
        return self.send_message(message)
    
    def send_chat(self, text):
        message = GameProtocol.create_chat_message(text, self.player_id)
        return self.send_message(message)
    
    def send_game_result(self, winner, reason):
        message = GameProtocol.create_game_result_message(winner, reason)
        return self.send_message(message)
    
    def disconnect(self):
        self.listening = False
        self.connected = False
        if self.socket:
            try:
                self.socket.close()
            except:
                pass

class Caro:
    def __init__(self, root):
        self.root = root
        self.root.title("🎮 Cờ Caro - AI Mạnh & Online")
        self.root.configure(bg=COLORS['bg'])
        
        # ===== KHỞI TẠO =====
        self.board = [['' for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
        self.move_history = []  # Lưu lịch sử các nước đi
        self.last_move = None
        self.game_over = False
        self.ai_thinking = False
        self.hover_cell = None
        
        # ===== CÀI ĐẶT =====
        self.game_mode = tk.StringVar(value="PvP")
        self.difficulty = tk.StringVar(value="Vừa")
        
        self.human_player = 'X'
        self.ai_player = 'O'
        self.current_player = 'X'
        self.move_number = 0
        
        # ===== AI MẠNH =====
        self.ai = CaroAI(difficulty='Vừa', player='O')
        
        # ===== NETWORK =====
        self.network = NetworkManager(self)
        self.connection_status = "disconnected"
        self.my_turn = True
        
        # ===== GIAO DIỆN =====
        self.setup_ui()
        self.draw_board()
        
        # ===== RADMIN INFO =====
        self.show_radmin_info()
    
    def get_radmin_ip(self):
        try:
            import socket
            hostname = socket.gethostname()
            all_ips = socket.gethostbyname_ex(hostname)[2]
            
            for ip in all_ips:
                if ip.startswith('26.') or ip.startswith('25.'):
                    return ip
            
            return socket.gethostbyname(hostname)
            
        except:
            return "127.0.0.1"
    
    def show_radmin_info(self):
        self.radmin_ip = self.get_radmin_ip()
        
        info_window = tk.Toplevel(self.root)
        info_window.title("📢 Hướng dẫn Radmin VPN")
        info_window.geometry("500x500")
        info_window.configure(bg=COLORS['bg'])
        info_window.transient(self.root)
        info_window.grab_set()
        
        tk.Label(
            info_window,
            text="🌐 CHƠI ONLINE VỚI RADMIN VPN",
            font=("Arial", 16, "bold"),
            bg=COLORS['bg'],
            fg=COLORS['highlight']
        ).pack(pady=10)
        
        ip_frame = tk.Frame(info_window, bg=COLORS['bg'])
        ip_frame.pack(pady=10, fill=tk.X, padx=20)
        
        tk.Label(
            ip_frame,
            text="IP Radmin của bạn:",
            font=("Arial", 12),
            bg=COLORS['bg'],
            fg=COLORS['text']
        ).pack()
        
        ip_label = tk.Label(
            ip_frame,
            text=self.radmin_ip,
            font=("Arial", 14, "bold"),
            bg=COLORS['board'],
            fg=COLORS['highlight'],
            padx=20,
            pady=10
        )
        ip_label.pack(pady=5)
        
        tk.Button(
            ip_frame,
            text="📋 Copy IP",
            command=lambda: self.copy_to_clipboard(self.radmin_ip),
            bg=COLORS['btn'],
            fg=COLORS['text'],
            font=("Arial", 10, "bold")
        ).pack(pady=5)
        
        instructions = tk.Text(
            info_window,
            height=20,
            width=50,
            font=("Arial", 10),
            bg=COLORS['board'],
            fg=COLORS['text'],
            wrap=tk.WORD
        )
        instructions.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)
        
        guide_text = """
        📋 HƯỚNG DẪN CHI TIẾT:
        
        1. CÀI RADMIN VPN:
           - Tải tại: https://www.radmin-vpn.com/
           - Cài đặt trên CẢ 2 máy
        
        2. TẠO KẾT NỐI:
           
           🔵 MÁY CHỦ (HOST):
           1. Mở Radmin VPN
           2. Chọn "Network" → "Create Network"
           3. Đặt tên: CaroGame
           4. Đặt mật khẩu: 123456
           5. Nhấn "Create"
           
           🔴 MÁY KHÁCH (CLIENT):
           1. Mở Radmin VPN
           2. Chọn "Network" → "Join Network"
           3. Nhập tên: CaroGame
           4. Nhập mật khẩu: 123456
           5. Nhấn "Join"
        
        3. CHƠI GAME:
           
           🔵 MÁY CHỦ:
           1. Nhập IP Radmin của bạn
           2. Click "Tạo phòng"
           3. Gửi IP cho bạn bè
           
           🔴 MÁY KHÁCH:
           1. Nhập IP Radmin của host
           2. Click "Tham gia"
           3. Bắt đầu chơi!
        """
        
        instructions.insert(1.0, guide_text)
        instructions.config(state='disabled')
        
        tk.Button(
            info_window,
            text="Đã hiểu!",
            command=info_window.destroy,
            bg=COLORS['btn'],
            fg=COLORS['text'],
            font=("Arial", 12, "bold")
        ).pack(pady=10)
    
    def copy_to_clipboard(self, text):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.show_chat_message(f"Đã copy IP: {text}", "SYSTEM")
    
    def setup_ui(self):
        main_frame = tk.Frame(self.root, bg=COLORS['bg'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Game board
        left_panel = tk.Frame(main_frame, bg=COLORS['board'])
        left_panel.pack(side=tk.LEFT, padx=(0, 10))
        
        self.canvas = tk.Canvas(
            left_panel,
            width=WINDOW_SIZE,
            height=WINDOW_SIZE,
            bg=COLORS['board'],
            highlightthickness=0
        )
        self.canvas.pack(padx=10, pady=10)
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Motion>", self.on_hover)
        self.canvas.bind("<Leave>", lambda e: self.clear_hover())
        
        # Right panel - Controls
        right_panel = tk.Frame(main_frame, bg=COLORS['bg'])
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Header
        header = tk.Frame(right_panel, bg=COLORS['bg'])
        header.pack(pady=5, fill=tk.X)
        
        tk.Label(
            header,
            text="🎮 CỜ CARO AI MẠNH",
            font=("Arial", 20, "bold"),
            bg=COLORS['bg'],
            fg=COLORS['highlight']
        ).pack()
        
        # Status
        self.status_label = tk.Label(
            right_panel,
            text="Lượt: X",
            font=("Arial", 14, "bold"),
            bg=COLORS['btn'],
            fg=COLORS['text'],
            padx=20,
            pady=10
        )
        self.status_label.pack(pady=10, fill=tk.X)
        
        # Game Mode Selection
        mode_frame = tk.LabelFrame(
            right_panel,
            text="🎯 Chế độ chơi",
            font=("Arial", 12, "bold"),
            bg=COLORS['bg'],
            fg=COLORS['text'],
            padx=10,
            pady=10
        )
        mode_frame.pack(pady=10, fill=tk.X)
        
        modes = [
            ("PvP", "👥 Người vs Người"),
            ("PvE", "🤖 Người vs AI"),
            ("Online", "🌐 Chơi Online")
        ]
        
        for mode, text in modes:
            rb = tk.Radiobutton(
                mode_frame,
                text=text,
                variable=self.game_mode,
                value=mode,
                bg=COLORS['bg'],
                fg=COLORS['text'],
                selectcolor=COLORS['btn'],
                font=("Arial", 10),
                command=self.on_game_mode_change
            )
            rb.pack(anchor="w", pady=2)
        
        # AI Difficulty Frame - LUÔN HIỂN THỊ KHI CHỌN PvE
        self.diff_frame = tk.LabelFrame(
            right_panel,
            text="⚡ Độ khó AI",
            font=("Arial", 12, "bold"),
            bg=COLORS['bg'],
            fg=COLORS['text'],
            padx=10,
            pady=10
        )
        
        difficulties = [
            ("Dễ", "🎮 Dễ - Heuristic cơ bản"),
            ("Vừa", "⚡ Vừa - Minimax + Alpha-Beta"),
            ("Khó", "🧠 Khó - AI mạnh với Heuristic nâng cao")
        ]
        
        for diff, text in difficulties:
            rb = tk.Radiobutton(
                self.diff_frame,
                text=text,
                variable=self.difficulty,
                value=diff,
                bg=COLORS['bg'],
                fg=COLORS['text'],
                selectcolor=COLORS['btn'],
                font=("Arial", 10),
                command=self.on_difficulty_change
            )
            rb.pack(anchor="w", pady=1)
        
        # Online Controls
        online_frame = tk.LabelFrame(
            right_panel,
            text="🌐 Kết nối Online",
            font=("Arial", 12, "bold"),
            bg=COLORS['bg'],
            fg=COLORS['text'],
            padx=10,
            pady=10
        )
        online_frame.pack(pady=10, fill=tk.X)
        
        tk.Label(
            online_frame,
            text="IP Radmin của đối thủ:",
            bg=COLORS['bg'],
            fg=COLORS['text']
        ).pack(anchor="w")
        
        self.ip_entry = tk.Entry(
            online_frame,
            font=("Arial", 10),
            width=30
        )
        self.ip_entry.pack(fill=tk.X, pady=5)
        self.ip_entry.insert(0, self.get_radmin_ip())
        
        port_frame = tk.Frame(online_frame, bg=COLORS['bg'])
        port_frame.pack(fill=tk.X, pady=5)
        
        tk.Label(
            port_frame,
            text="Port:",
            bg=COLORS['bg'],
            fg=COLORS['text']
        ).pack(side=tk.LEFT)
        
        self.port_entry = tk.Entry(
            port_frame,
            font=("Arial", 10),
            width=10
        )
        self.port_entry.pack(side=tk.LEFT, padx=5)
        self.port_entry.insert(0, str(PORT))
        
        btn_frame = tk.Frame(online_frame, bg=COLORS['bg'])
        btn_frame.pack(pady=10, fill=tk.X)
        
        tk.Button(
            btn_frame,
            text="🖥️ Tạo phòng",
            command=self.host_game,
            bg=COLORS['btn'],
            fg=COLORS['text'],
            font=("Arial", 10, "bold")
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        tk.Button(
            btn_frame,
            text="🔗 Tham gia",
            command=self.join_game,
            bg=COLORS['btn'],
            fg=COLORS['text'],
            font=("Arial", 10, "bold")
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        tk.Button(
            online_frame,
            text="📖 Hướng dẫn Radmin",
            command=self.show_radmin_info,
            bg=COLORS['btn_hover'],
            fg=COLORS['text'],
            font=("Arial", 10)
        ).pack(fill=tk.X, pady=5)
        
        self.conn_status_label = tk.Label(
            online_frame,
            text="🟡 Chưa kết nối",
            bg=COLORS['bg'],
            fg="gray",
            font=("Arial", 10)
        )
        self.conn_status_label.pack(pady=5)
        
        # Game Controls - THÊM NÚT UNDO
        control_frame = tk.LabelFrame(
            right_panel,
            text="🕹️ Điều khiển game",
            font=("Arial", 12, "bold"),
            bg=COLORS['bg'],
            fg=COLORS['text'],
            padx=10,
            pady=10
        )
        control_frame.pack(pady=10, fill=tk.X)
        
        # NÚT "CHƠI LẠI" VÀ "UNDO" TRONG KHUNG LƯỚI
        control_grid = tk.Frame(control_frame, bg=COLORS['bg'])
        control_grid.pack(fill=tk.X)
        
        # Nút "Chơi lại"
        tk.Button(
            control_grid,
            text="🔄 Chơi lại",
            command=self.reset_game,
            bg=COLORS['btn'],
            fg=COLORS['text'],
            font=("Arial", 11, "bold"),
            height=2,
            width=12
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2, pady=2)
        
        # NÚT "UNDO" MỚI THÊM
        tk.Button(
            control_grid,
            text="↩️ Undo",
            command=self.undo_move,
            bg=COLORS['btn_hover'],
            fg=COLORS['text'],
            font=("Arial", 11, "bold"),
            height=2,
            width=12
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2, pady=2)
        
        # AI Info Display
        ai_info_frame = tk.LabelFrame(
            right_panel,
            text="🤖 Thông tin AI",
            font=("Arial", 12, "bold"),
            bg=COLORS['bg'],
            fg=COLORS['text'],
            padx=10,
            pady=10
        )
        ai_info_frame.pack(pady=10, fill=tk.X)
        
        self.ai_info_label = tk.Label(
            ai_info_frame,
            text="Độ khó: Vừa\nNodes: 0\nPruned: 0",
            bg=COLORS['bg'],
            fg=COLORS['debug'],
            font=("Consolas", 9),
            justify=tk.LEFT
        )
        self.ai_info_label.pack(anchor="w")
        
        # Chat Area
        chat_frame = tk.LabelFrame(
            right_panel,
            text="💬 Trò chuyện",
            font=("Arial", 12, "bold"),
            bg=COLORS['bg'],
            fg=COLORS['text'],
            padx=10,
            pady=10
        )
        chat_frame.pack(pady=10, fill=tk.BOTH, expand=True)
        
        self.chat_display = tk.Text(
            chat_frame,
            height=10,
            font=("Arial", 9),
            bg=COLORS['board'],
            fg=COLORS['text'],
            state='disabled'
        )
        self.chat_display.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        chat_input_frame = tk.Frame(chat_frame, bg=COLORS['bg'])
        chat_input_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.chat_entry = tk.Entry(
            chat_input_frame,
            font=("Arial", 10),
            bg=COLORS['board'],
            fg=COLORS['text']
        )
        self.chat_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.chat_entry.bind("<Return>", self.send_chat_message)
        
        tk.Button(
            chat_input_frame,
            text="Gửi",
            command=self.send_chat_message,
            bg=COLORS['btn'],
            fg=COLORS['text'],
            font=("Arial", 10)
        ).pack(side=tk.LEFT, padx=5)
        
        # Game Info
        info_frame = tk.LabelFrame(
            right_panel,
            text="📊 Thông tin game",
            font=("Arial", 12, "bold"),
            bg=COLORS['bg'],
            fg=COLORS['text'],
            padx=10,
            pady=10
        )
        info_frame.pack(pady=10, fill=tk.X)
        
        self.info_label = tk.Label(
            info_frame,
            text="Số nước: 0\nChế độ: PvP\nĐộ khó: Vừa",
            bg=COLORS['bg'],
            fg=COLORS['text'],
            font=("Arial", 10),
            justify=tk.LEFT
        )
        self.info_label.pack(anchor="w")
        
        self.on_game_mode_change()
    
    def on_game_mode_change(self):
        """Xử lý khi thay đổi chế độ chơi"""
        mode = self.game_mode.get()
        
        if mode == "PvE":
            self.diff_frame.pack(pady=10, fill=tk.X)  # HIỂN THỊ khi PvE
            self.reset_game()
        else:
            self.diff_frame.pack_forget()  # ẨN khi không phải PvE
        
        self.update_info()
    
    def on_difficulty_change(self):
        """Xử lý khi thay đổi độ khó AI"""
        self.ai.difficulty = self.difficulty.get()
        self.update_ai_info()
        
        if self.game_mode.get() == "PvE" and not self.game_over:
            if self.current_player == self.ai_player:
                self.ai_thinking = False
                self.ai_move()
    
    def update_ai_info(self):
        """Cập nhật thông tin AI"""
        info = f"Độ khó: {self.difficulty.get()}\n"
        info += f"Nodes: {self.ai.nodes_evaluated}\n"
        info += f"Pruned: {self.ai.pruned_count}"
        self.ai_info_label.config(text=info)
    
    def update_info(self):
        mode = self.game_mode.get()
        info = f"Số nước: {self.move_number}\n"
        info += f"Chế độ: {mode}\n"
        
        if mode == "PvE":
            info += f"Độ khó: {self.difficulty.get()}"
        elif mode == "Online":
            info += f"Trạng thái: {self.connection_status}"
        
        self.info_label.config(text=info)
    
    # ================== GAME LOGIC ==================
    def draw_board(self):
        self.canvas.delete("all")
        
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                x1 = PADDING + c * CELL_SIZE
                y1 = PADDING + r * CELL_SIZE
                x2 = x1 + CELL_SIZE
                y2 = y1 + CELL_SIZE
                
                fill_color = COLORS['board']
                if self.last_move and self.last_move == (r, c):
                    fill_color = COLORS['cell_last']
                elif self.hover_cell and self.hover_cell == (r, c) and self.board[r][c] == '':
                    fill_color = COLORS['cell_hover']
                
                self.canvas.create_rectangle(
                    x1, y1, x2, y2,
                    fill=fill_color,
                    outline=COLORS['line'],
                    width=1
                )
                
                if self.board[r][c]:
                    cx = x1 + CELL_SIZE // 2
                    cy = y1 + CELL_SIZE // 2
                    
                    if self.board[r][c] == 'X':
                        offset = 12
                        self.canvas.create_line(
                            cx-offset, cy-offset, cx+offset, cy+offset,
                            fill=COLORS['x_color'], width=4, capstyle=tk.ROUND
                        )
                        self.canvas.create_line(
                            cx-offset, cy+offset, cx+offset, cy-offset,
                            fill=COLORS['x_color'], width=4, capstyle=tk.ROUND
                        )
                    else:
                        self.canvas.create_oval(
                            cx-13, cy-13, cx+13, cy+13,
                            outline=COLORS['o_color'], width=4
                        )
    
    def on_hover(self, event):
        if self.game_over or self.ai_thinking:
            return
        
        col = (event.x - PADDING) // CELL_SIZE
        row = (event.y - PADDING) // CELL_SIZE
        
        if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
            if self.board[row][col] == '':
                self.hover_cell = (row, col)
                self.canvas.config(cursor="hand2")
            else:
                self.hover_cell = None
                self.canvas.config(cursor="")
        else:
            self.clear_hover()
        
        self.draw_board()
    
    def clear_hover(self):
        self.hover_cell = None
        self.canvas.config(cursor="")
        self.draw_board()
    
    def click(self, event):
        if self.game_over or self.ai_thinking:
            return
        
        if self.game_mode.get() == "Online" and not self.my_turn:
            self.show_chat_message("Chưa đến lượt của bạn!", "SYSTEM")
            return
        
        col = (event.x - PADDING) // CELL_SIZE
        row = (event.y - PADDING) // CELL_SIZE
        
        if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
            if self.board[row][col] == '':
                self.make_move(row, col)
    
    def make_move(self, row, col):
        # Lưu nước đi vào lịch sử
        self.move_history.append({
            'row': row,
            'col': col,
            'player': self.current_player,
            'board': [row[:] for row in self.board],  # Sao chép board
            'move_number': self.move_number,
            'game_over': self.game_over,
            'current_player': self.current_player
        })
        
        # Giới hạn lịch sử để tránh tốn bộ nhớ
        if len(self.move_history) > 50:
            self.move_history.pop(0)
        
        self.board[row][col] = self.current_player
        self.last_move = (row, col)
        self.move_number += 1
        self.hover_cell = None
        
        if self.game_mode.get() == "Online" and self.network.connected:
            self.network.send_move(row, col, self.current_player, self.move_number)
            self.my_turn = False
        
        self.draw_board()
        self.update_status()
        self.update_info()
        
        if self.check_win(row, col):
            winner = self.current_player
            self.end_game(f"{winner} THẮNG!")
            return
        
        if self.is_board_full():
            self.end_game("HÒA!")
            return
        
        self.switch_player()
        
        if self.game_mode.get() == "PvE" and self.current_player == self.ai_player and not self.game_over:
            self.ai_thinking = True
            self.status_label.config(text="🤖 AI đang tính toán...")
            threading.Thread(target=self.ai_move, daemon=True).start()
    
    def undo_move(self):
        """Hoàn tác nước đi"""
        if not self.move_history or self.game_over:
            self.show_chat_message("Không có nước đi để hoàn tác!", "SYSTEM")
            return
        
        if self.game_mode.get() == "Online":
            self.show_chat_message("Không thể Undo khi chơi Online!", "SYSTEM")
            return
        
        if self.ai_thinking:
            self.ai_thinking = False
            self.show_chat_message("Đã dừng AI đang suy nghĩ!", "SYSTEM")
        
        # Lấy trạng thái trước đó
        previous_state = self.move_history.pop()
        
        # Khôi phục board
        self.board = previous_state['board']
        
        # Khôi phục các trạng thái khác
        self.current_player = previous_state['current_player']
        self.move_number = previous_state['move_number']
        self.game_over = previous_state['game_over']
        
        # Cập nhật last_move
        if self.move_history:
            last = self.move_history[-1]
            self.last_move = (last['row'], last['col'])
        else:
            self.last_move = None
        
        # Cập nhật AI nếu cần
        if self.game_mode.get() == "PvE" and self.current_player == self.ai_player:
            self.ai_thinking = False
        
        # Vẽ lại bàn cờ
        self.draw_board()
        self.update_status()
        self.update_info()
        
        self.show_chat_message(f"Đã hoàn tác nước đi của {previous_state['player']} tại ({previous_state['row']},{previous_state['col']})", "SYSTEM")
    
    def ai_move(self):
        time.sleep(0.5)
        
        move = self.ai.get_move(self.board, self.last_move)
        
        if move:
            self.root.after(0, lambda: self.finalize_ai_move(move))
    
    def finalize_ai_move(self, move):
        self.ai_thinking = False
        row, col = move
        self.make_move(row, col)
        
        # Cập nhật AI info
        self.update_ai_info()
        
        info = f"AI ({self.difficulty.get()}) đi: ({row},{col})"
        self.show_chat_message(info, "AI")
    
    def switch_player(self):
        self.current_player = 'O' if self.current_player == 'X' else 'X'
        self.update_status()
    
    def update_status(self):
        if self.game_over:
            return
        
        mode = self.game_mode.get()
        
        if mode == "Online":
            if self.my_turn:
                status = f"✅ Lượt của bạn ({self.current_player})"
            else:
                status = f"⏳ Chờ đối thủ..."
        elif mode == "PvE":
            if self.current_player == self.ai_player:
                status = f"🤖 Lượt AI ({self.ai_player})"
            else:
                status = f"🎮 Lượt của bạn ({self.current_player})"
        else:
            status = f"🎮 Lượt: {self.current_player}"
        
        self.status_label.config(text=status)
    
    def check_win(self, row, col):
        player = self.board[row][col]
        
        def count(dx, dy):
            cnt = 1
            for d in (1, -1):
                i = 1
                while True:
                    r = row + dy * d * i
                    c = col + dx * d * i
                    if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and self.board[r][c] == player:
                        cnt += 1
                        i += 1
                    else:
                        break
            return cnt

        return any(count(dx, dy) >= 5 for dx, dy in [(1,0),(0,1),(1,1),(1,-1)])
    
    def is_board_full(self):
        return all(self.board[r][c] != '' for r in range(BOARD_SIZE) for c in range(BOARD_SIZE))
    
    def end_game(self, message):
        self.game_over = True
        self.status_label.config(text=message)
        
        if self.game_mode.get() == "Online" and self.network.connected:
            self.network.send_game_result(self.current_player, message)
        
        self.canvas.create_rectangle(
            WINDOW_SIZE//4, WINDOW_SIZE//2 - 40,
            WINDOW_SIZE*3//4, WINDOW_SIZE//2 + 40,
            fill=COLORS['btn'], outline=COLORS['highlight'], width=3
        )
        self.canvas.create_text(
            WINDOW_SIZE//2, WINDOW_SIZE//2,
            text=message,
            font=("Arial", 20, "bold"),
            fill=COLORS['highlight']
        )
        
        self.show_chat_message(f"Kết thúc: {message}", "SYSTEM")
    
    def reset_game(self):
        self.board = [['' for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
        self.move_history.clear()
        self.game_over = False
        self.current_player = 'X'
        self.move_number = 0
        self.my_turn = True
        self.last_move = None
        self.ai_thinking = False
        self.hover_cell = None
        
        self.chat_display.config(state='normal')
        self.chat_display.delete(1.0, tk.END)
        self.chat_display.config(state='disabled')
        
        self.draw_board()
        self.update_status()
        self.update_info()
        self.update_ai_info()
        
        self.show_chat_message("Game đã được reset!", "SYSTEM")
    
    # ================== NETWORK FUNCTIONS ==================
    def host_game(self):
        ip = self.ip_entry.get()
        try:
            port = int(self.port_entry.get())
        except:
            port = PORT
        
        self.game_mode.set("Online")
        self.reset_game()
        
        if self.network.start_server(ip, port):
            self.connection_status = "hosting"
            self.conn_status_label.config(text="🟡 Đang chờ...", fg="orange")
            self.my_turn = True
            
            self.show_chat_message(f"Đã tạo phòng tại {ip}:{port}", "SYSTEM")
        else:
            self.conn_status_label.config(text="❌ Lỗi server", fg="red")
    
    def join_game(self):
        ip = self.ip_entry.get()
        try:
            port = int(self.port_entry.get())
        except:
            port = PORT
        
        self.game_mode.set("Online")
        self.reset_game()
        
        if self.network.connect_to_server(ip, port):
            self.connection_status = "connected"
            self.conn_status_label.config(text="✅ Đã kết nối", fg="green")
            self.my_turn = False
            
            self.show_chat_message(f"Đã kết nối đến {ip}:{port}", "SYSTEM")
        else:
            self.conn_status_label.config(text="❌ Lỗi kết nối", fg="red")
    
    def on_connection_lost(self):
        self.connection_status = "disconnected"
        self.conn_status_label.config(text="❌ Mất kết nối", fg="red")
        self.show_chat_message("Đã mất kết nối!", "SYSTEM")
    
    def handle_opponent_move(self, row, col, player):
        if self.game_over:
            return
        
        self.board[row][col] = player
        self.last_move = (row, col)
        self.move_history.append((row, col, player, self.move_number))
        self.move_number += 1
        
        self.draw_board()
        
        if self.check_win(row, col):
            self.end_game(f"{player} THẮNG!")
            return
        
        if self.is_board_full():
            self.end_game("HÒA!")
            return
        
        self.current_player = 'O' if player == 'X' else 'X'
        self.my_turn = True
        self.update_status()
        self.update_info()
        
        self.show_chat_message(f"Đối thủ đi: ({row}, {col})", "OPPONENT")
    
    def handle_game_result(self, winner, reason, draw=False):
        if draw:
            message = "HÒA!"
        else:
            message = f"{winner} THẮNG!"
        
        self.end_game(message)
        self.show_chat_message(f"Đối thủ: {message}", "OPPONENT")
    
    def send_chat_message(self, event=None):
        text = self.chat_entry.get()
        if text:
            if self.game_mode.get() == "Online" and self.network.connected:
                self.network.send_chat(text)
                self.show_chat_message(text, "YOU")
            else:
                self.show_chat_message(text, "YOU")
            self.chat_entry.delete(0, tk.END)
    
    def show_chat_message(self, text, sender):
        self.chat_display.config(state='normal')
        
        colors = {
            "YOU": COLORS['x_color'],
            "OPPONENT": COLORS['o_color'],
            "SYSTEM": COLORS['highlight'],
            "AI": COLORS['debug']
        }
        
        color = colors.get(sender, COLORS['text'])
        timestamp = datetime.now().strftime("%H:%M")
        
        if sender == "YOU":
            display = f"[{timestamp}] Bạn: {text}\n"
        elif sender == "OPPONENT":
            display = f"[{timestamp}] Đối thủ: {text}\n"
        elif sender == "AI":
            display = f"[{timestamp}] 🤖 AI: {text}\n"
        else:
            display = f"[{timestamp}] {text}\n"
        
        self.chat_display.insert(tk.END, display)
        self.chat_display.tag_add(sender, "end-2c linestart", "end-1c lineend")
        self.chat_display.tag_config(sender, foreground=color)
        
        self.chat_display.see(tk.END)
        self.chat_display.config(state='disabled')

# ================== MAIN ==================
if __name__ == "__main__":
    root = tk.Tk()
    root.title("🎮 Cờ Caro AI Mạnh - Heuristic & Minimax & Undo")
    
    window_width = 1100
    window_height = 750
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    
    center_x = int(screen_width/2 - window_width/2)
    center_y = int(screen_height/2 - window_height/2)
    
    root.geometry(f'{window_width}x{window_height}+{center_x}+{center_y}')
    root.resizable(True, True)
    
    game = Caro(root)
    
    game.show_chat_message("🎮 CHÀO MỪNG ĐẾN VỚI CỜ CARO AI MẠNH!", "SYSTEM")
    game.show_chat_message("🤖 AI sử dụng: Heuristic, Manhattan, Euclidean, Minimax, Alpha-Beta", "SYSTEM")
    game.show_chat_message("↩️ Thêm tính năng UNDO để hoàn tác nước đi!", "SYSTEM")
    game.show_chat_message("⚡ Chọn chế độ PvE để thử thách với AI 3 cấp độ!", "SYSTEM")
    
    root.mainloop()