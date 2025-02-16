# AIF Project Movie

## Team Members
- **Dinh Nam MAI**
- **Minh Thi BUI**
- **Phuc Luan NGUYEN**
- **Hieu PHAM**
## Project Overview
The goal of this project is to develop a web application that helps users perform various movie-related operations, such as:
- Detecting whether an uploaded image is a movie poster.
- Predicting the genre of a movie based on its poster.
- Recommending movies based on their posters or plots.

This project consists of four main parts:
1. **Movie Genre Prediction**: Train a pre-trained model to predict the genre of a movie based on its poster and serve it via a REST API.
2. **Poster-Based Recommendation**: Implement a content-based recommendation system using movie posters.
3. **Plot-Based Recommendation**: Develop a recommendation system using movie plot embeddings.
4. **Out-of-Distribution (OOD) Detection**: Modify the first part to check whether the uploaded image is a movie poster before predicting its genre.

## Prerequisites
Before running the project, make sure you have the following installed:
- [Docker](https://www.docker.com/)
- [Docker Compose](https://docs.docker.com/compose/)

## Build and Run with Docker Compose

### Build the Docker Images
To build the required images, run:
```sh
docker-compose build
```

### Start the Containers
To launch the application, run:
```sh
docker-compose up
```

### Stop and delete the Containers
To stop the running containers, use:
```sh
docker-compose down
```

## Access the Application
Once the containers are running, you can access the web application at:
- **Web Interface**: [http://localhost:7860](http://localhost:7860)

## Web Demo
🔗 **Live Demo**: [https://aif1-production.up.railway.app](https://aif1-production.up.railway.app)

## Contributors
We appreciate any contributions! Feel free to submit pull requests or report issues.

---
🚀 **Happy coding!**