import requests
from bs4 import BeautifulSoup

url = "https://www.imdb.com/title/tt1375666/reviews"  # example movie review URL

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36"
}

response = requests.get(url, headers=headers)

print("Status Code:", response.status_code)
if response.status_code == 200:
    soup = BeautifulSoup(response.text, 'html.parser')
    reviews = soup.find_all('div', class_='text show-more__control')
    for review in reviews[:5]:
        print(review.text)
else:
    print("Failed to fetch page: ", response.status_code)
