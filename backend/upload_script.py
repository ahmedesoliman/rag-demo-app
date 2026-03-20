import requests

with open('../README.md', 'rb') as f:
    r = requests.post('http://127.0.0.1:8000/upload', files={'file': ('README.md', f, 'text/markdown')})
    print(r.status_code)
    print(r.text)
