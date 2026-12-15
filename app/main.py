from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

# import routes
from routes.main_routes import router as main_router
from routes.vis_routes import router as vis_router
from routes.data_routes import router as data_router

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

# Mounting static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Include the router
app.include_router(main_router)
app.include_router(vis_router, prefix="/vis")
app.include_router(data_router, prefix="/data")


# Browser hardening headers. No full CSP: pages use inline scripts and third-party CDNs.
# frame-ancestors 'self' keeps the same-origin 3D iframes working.
@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers.update({
        "Strict-Transport-Security": "max-age=31536000",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "SAMEORIGIN",
        "Content-Security-Policy": "frame-ancestors 'self'",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    })
    return response
