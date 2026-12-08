from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from backend.api.endpoints import authors, books, categories

app = FastAPI(
    title="Book Management API",
    description="API for managing books, authors, categories and book covers",
    version="1.0.0",
)

# Include routers
app.include_router(authors.router, prefix="/authors", tags=["authors"])
app.include_router(books.router, prefix="/books", tags=["books"])
app.include_router(categories.router, prefix="/categories", tags=["categories"])


@app.get("/")
def read_root():
    return {"message": "Welcome to the Book Management API"}
