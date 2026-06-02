from fastapi import FastAPI
from pydantic import BaseModel

from classifier import check_comment

app = FastAPI()

class CommentRequest(BaseModel):
    comment: str


@app.post("/check_comment")
def check_comment_api(data: CommentRequest):

    return check_comment(data.comment)