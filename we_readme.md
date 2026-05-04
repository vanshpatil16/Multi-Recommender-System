# 🥘 Rasoi Rang (रसोई रंग)
### *Where Heritage Meets Modern Kitchens*

[![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://reactjs.org/)
[![Node.js](https://img.shields.io/badge/Node.js-43853D?style=for-the-badge&logo=node.js&logoColor=white)](https://nodejs.org/)
[![MongoDB](https://img.shields.io/badge/MongoDB-4EA94B?style=for-the-badge&logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![Bootstrap](https://img.shields.io/badge/Bootstrap-563D7C?style=for-the-badge&logo=bootstrap&logoColor=white)](https://getbootstrap.com/)

**Rasoi Rang** is a premium, community-driven Indian recipe sharing platform designed with a modern editorial aesthetic. It serves as a digital bridge between traditional ancestral culinary wisdom and the contemporary home cook.

---

## ✨ Key Features

- **📖 Editorial Recipe Showcase**: A beautifully curated grid with "Featured" highlights and smooth interactions.
- **🎨 Modern Design System**: A clean, high-contrast UI using **Playfair Display** for typography and **Saffron (#F4A623)** accents.
- **🔐 Secure Authentication**: Full user registration and login system using JWT and Bcrypt.
- **📸 Cloud-Based Media**: Seamless image uploads and management via **Cloudinary**.
- **🔍 Advanced Search & Filter**: Instant search results and category-based filtering with easy-to-use pill buttons.
- **📜 Kitchen Tales (Blog)**: A dedicated space for long-form culinary articles and heritage stories.
- **📱 Fully Responsive**: A mobile-first design that looks stunning on every device.

---

## 🧠 Web Development Concepts Used

This project implements various advanced web development principles:

1.  **MERN Stack Integration**: A full-stack architecture using MongoDB (Database), Express (Backend Framework), React (Frontend Library), and Node.js (Runtime Environment).
2.  **RESTful API Design**: Built-in endpoints follow REST principles for scalable and predictable data communication.
3.  **State Management**: Utilizing React's `useState` and `useEffect` hooks for dynamic UI updates and persistent user sessions via `localStorage`.
4.  **JSON Web Token (JWT) Auth**: Secure, stateless authentication for protected routes and user actions.
5.  **Component Architecture**: Reusable React components (Navbar, Footer, RecipeCard) to ensure a DRY (Don't Repeat Yourself) codebase.
6.  **Responsive Web Design (RWD)**: Utilizing Bootstrap 5's grid system and custom CSS media queries for cross-device compatibility.
7.  **Cloud Media Management**: Handling large binary data (images) externally via Cloudinary to optimize server performance.
8.  **SEO & Semantic HTML**: Using proper HTML5 elements and metadata to improve search visibility and accessibility.

---

## 🛠️ Tech Stack

**Frontend:**
- **React 18** (Vite-powered)
- **Bootstrap 5** (Layout & Components)
- **React Icons** & **React Router Dom v6**
- **Axios** (API communication)

**Backend:**
- **Node.js** & **Express**
- **MongoDB** & **Mongoose** (ODM)
- **Cloudinary** (Image Storage)
- **Multer** (File Handling)

---

## 🚀 Getting Started

### Prerequisites
- Node.js installed on your machine
- MongoDB Atlas account (or local MongoDB)
- Cloudinary account for image hosting

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/rasoi-rang.git
   cd rasoi-rang
   ```

2. **Backend Setup:**
   ```bash
   cd backend
   npm install
   ```
   - Create a `.env` file based on `.env.example`:
     ```env
     PORT=5000
     MONGO_URI=your_mongodb_uri
     JWT_SECRET=your_jwt_secret
     CLOUDINARY_CLOUD_NAME=your_name
     CLOUDINARY_API_KEY=your_key
     CLOUDINARY_API_SECRET=your_secret
     ```
   - Run the server: `npm run dev`

3. **Frontend Setup:**
   ```bash
   cd ../frontend
   npm install
   ```
   - Create a `.env` file based on `.env.example`:
     ```env
     VITE_API_BASE_URL=http://localhost:5000/api
     ```
   - Run the client: `npm run dev`

---

## 📁 Project Structure

```text
rasoi-rang/
├── backend/
│   ├── config/         # Database and Cloudinary configs
│   ├── controllers/    # API logic
│   ├── middleware/     # Auth and error handling
│   ├── models/         # Mongoose schemas
│   ├── routes/         # API endpoints
│   └── server.js       # Main entry point
├── frontend/
│   ├── src/
│   │   ├── components/ # Reusable UI components
│   │   ├── pages/      # Full page layouts
│   │   ├── api/        # Axios instances
│   │   └── App.jsx     # Main routing
│   └── index.html
└── README.md
```

---

## 🎨 Design Guidelines

- **Primary Font**: `Playfair Display` (Headings)
- **Body Font**: `Lato` (Standard UI)
- **Brand Colors**:
  - **Saffron**: `#F4A623` (Accents, Buttons, Tags)
  - **Onyx**: `#1a1a1a` (Secondary Elements)
  - **Pearl**: `#FFFFFF` (Background)

---

## 🤝 Community

We believe every recipe is a secret meant to be shared. If you'd like to contribute or report an issue, feel free to open a Pull Request or visit our [Contact Page](http://localhost:5173/contact).

**Happy Cooking!** 🥘✨
