"""AWS Lambda entry point.

Lambda calls handler.handler(event, context). Mangum translates the Lambda
event (from the Function URL) into a normal web request for our FastAPI app and
translates the answer back. In the Lambda console set Handler = handler.handler
"""
from mangum import Mangum

from main import app

handler = Mangum(app, lifespan="off")
