def register_routes(app, require_auth):
    @app.get("/health", const=True)
    def health():
        return {"ok": True}
