import os
import json
import copy
import random

class ChessGameTool:
    def __init__(self):
        self.state_path = './snapshots/chess_game_state.json'
        self.allowed_roots = ['./dataset/', './snapshots/', './learning_corpus/', './tools/']
        self.board_size = 8
        self.initial_board = self._get_initial_board()

    def _validate_path(self, path):
        for root in self.allowed_roots:
            if path.startswith(root):
                return True
        return False

    def _get_initial_board(self):
        board = [['' for _ in range(self.board_size)] for _ in range(self.board_size)]
        back_row = ['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R']
        pawn_row = ['P'] * 8
        for c in range(8):
            board[0][c] = back_row[c]
            board[1][c] = pawn_row[c]
            board[6][c] = pawn_row[c].lower()
            board[7][c] = back_row[c].lower()
        return board

    def _load_state(self):
        if not self._validate_path(self.state_path):
            return None
        if os.path.exists(self.state_path):
            try:
                with open(self.state_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return None
        return None

    def _save_state(self, state):
        if not self._validate_path(self.state_path):
            return False
        try:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            with open(self.state_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, ensure_ascii=False)
            return True
        except:
            return False

    def _check_win(self, board):
        white_king = False
        black_king = False
        for row in board:
            for cell in row:
                if cell == 'K':
                    white_king = True
                if cell == 'k':
                    black_king = True
        if not white_king:
            return 'black_win'
        if not black_king:
            return 'white_win'
        return 'ongoing'

    def _get_valid_pieces(self, board, turn):
        pieces = []
        for r in range(self.board_size):
            for c in range(self.board_size):
                piece = board[r][c]
                if turn == 'white' and piece.isupper() and piece != '':
                    pieces.append((r, c))
                elif turn == 'black' and piece.islower() and piece != '':
                    pieces.append((r, c))
        return pieces

    def _execute_ai_move(self, state):
        board = state['board']
        turn = state['turn']
        pieces = self._get_valid_pieces(board, turn)
        if not pieces:
            return "No valid moves for AI"
        from_pos = random.choice(pieces)
        targets = []
        for r in range(self.board_size):
            for c in range(self.board_size):
                target_piece = board[r][c]
                if turn == 'white':
                    if target_piece == '' or target_piece.islower():
                        targets.append((r, c))
                else:
                    if target_piece == '' or target_piece.isupper():
                        targets.append((r, c))
        if not targets:
            return "AI cannot find target"
        to_pos = random.choice(targets)
        board[to_pos[0]][to_pos[1]] = board[from_pos[0]][from_pos[1]]
        board[from_pos[0]][from_pos[1]] = ''
        state['turn'] = 'black' if turn == 'white' else 'white'
        state['history'].append(f"AI moved {from_pos} to {to_pos}")
        return f"AI moved from {from_pos} to {to_pos}"

    def run(self, **kwargs) -> str:
        try:
            action = kwargs.get('action', 'status')
            state = self._load_state()
            if state is None:
                state = {'board': self._get_initial_board(), 'turn': 'white', 'history': []}
            
            res = ""
            if action == 'init':
                state = {'board': self._get_initial_board(), 'turn': 'white', 'history': []}
                self._save_state(state)
                res = "Game initialized"
            elif action == 'move':
                move = kwargs.get('move')
                if not move:
                    return "Error: Move required"
                try:
                    coords = [int(x) for x in move.split(',')]
                    if len(coords) != 4:
                        raise ValueError
                    r1, c1, r2, c2 = coords
                    if not (0 <= r1 < 8 and 0 <= c1 < 8 and 0 <= r2 < 8 and 0 <= c2 < 8):
                        return "Error: Coordinates out of bounds"
                    piece = state['board'][r1][c1]
                    if piece == '':
                        return "Error: No piece at source"
                    if state['turn'] == 'white' and not piece.isupper():
                        return "Error: Not your piece"
                    if state['turn'] == 'black' and not piece.islower():
                        return "Error: Not your piece"
                    state['board'][r2][c2] = piece
                    state['board'][r1][c1] = ''
                    state['turn'] = 'black' if state['turn'] == 'white' else 'white'
                    state['history'].append(f"User moved {r1},{c1} to {r2},{c2}")
                    self._save_state(state)
                    res = f"Move {r1},{c1} to {r2},{c2} success"
                except Exception as e:
                    return f"Error: Invalid move format"
            elif action == 'ai_move':
                msg = self._execute_ai_move(state)
                self._save_state(state)
                res = msg
            elif action == 'status':
                board_str = "\n".join(["".join([p if p else '.' for p in row]) for row in state['board']])
                res = f"Turn: {state['turn']}\n{board_str}"
            elif action == 'check_win':
                status = self._check_win(state['board'])
                res = f"Game Status: {status}"
            else:
                res = "Unknown action"
            
            return res
        except Exception as e:
            return f"Error: {str(e)}"