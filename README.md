# 🎥 AIF Project Movie

## 👥 Team Members

- **Dinh Nam MAI**
- **Minh Thi BUI**
- **Phuc Luan NGUYEN**
- **Hieu PHAM**

## 📌 About This Project

AIF Project Movie is a web platform that uses AI for movie-related tasks:

- 🎭 **Detect Movie Posters**: Check if an uploaded image is a valid movie poster. You can upload multiple images at the same time for this functionality.
  
  <img src='/samples_readme/not%20a%20poster%20pred.png' width='400px'>
- 🎬 **Predict Movie Genre**: Identify a movie's genre based on its poster. You can upload multiple images at the same time for this functionality.
  
  <img src='/samples_readme/poster%20genre%20pred.png' width='400px'>
- 🖼️ **Poster-Based Recommendation**: Find 5 similar movies using poster features.
  
  <img src='/samples_readme/poster%20recommend.png' width='400px'>
- 📖 **Plot-Based Recommendation**: Suggest 5 movies based on plot descriptions.
  
  <img src='/samples_readme/plot%20recommend.png' width='400px'>

## 🛠️ What You Need

You need these installed to run the project:

- 🐳 [Docker](https://www.docker.com/)
- 🏗️ [Docker Compose](https://docs.docker.com/compose/)

## 🚀 How to Run

### 📥 **Clone the Repository**
Before building the project, clone the GitHub repository:
```sh
git clone https://github.com/maidinhnam/AIF1.git
cd AIF1
```

Make sure to open a terminal in the project directory before running the following commands.

### 1️⃣ **Build the Project** 🏗️

Run:

```sh
docker-compose build
```

### 2️⃣ **Start the Containers** ▶️

Run:

```sh
docker-compose up
```
After this command, we need to wait for a while until the API restarts completely (see image below), unless we encounter the API error.
![image](/samples_readme/docker-up%20success.png)

### 3️⃣ **Use the Web Platform** 🌐

Go to:

- 🔗 **[http://localhost:7860](http://localhost:7860)**

### 4️⃣ **Stop the Containers** 🛑

To stop the app, press **Ctrl + C** in the terminal where it's running.

To remove the containers, run:

```sh
docker-compose down
```

## 🌍 Try Online

If you don’t have Docker or are unfamiliar with IT techniques, don’t worry! You can try the web platform online (you can contact us to turn on the website since it is usually hibernated to save the resources):

🔗 **[AIF Project Movie Demo](https://aif1-production.up.railway.app)**

## 🖥️ Linux Users

You need to run commands with `sudo`, if not you will get a permission error.

## 📌 Important Notes

This project is designed to help us become familiar with the tools used in Data Science. Therefore, the primary goal is not model performance.

We invite you to see some examples in the `./samples_readme/` directory.

## 🚀 Looking for Improvements

Thank you for reviewing our project! If you have any suggestions to improve the model's performance or enhance the user interface, feel free to share them with us!
