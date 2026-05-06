import socket

def check_port(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) == 0

print(f"localhost:8001: {check_port('localhost', 8001)}")
print(f"127.0.0.1:8001: {check_port('127.0.0.1', 8001)}")
