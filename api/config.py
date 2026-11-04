from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Paths — overridable via env for Docker volume-mounted deployments
    models_dir: Path = Path("models")
    det_speed_model: str = "DetB1.pt"
    det_accuracy_model: str = "DetA1.pt"
    cls_speed_model: str = "ClassB1.pt"
    cls_accuracy_model: str = "vgg11.pt"
    cls_accuracy_onnx_model: str = "vgg11.int8.onnx"
    segment_model: str = "SegmentA.pt"

    # YOLO inference defaults
    yolo_conf: float = 0.25
    yolo_iou: float = 0.45
    device: str = "cpu"
    use_onnx: bool = False

    # Rate limiting (requests per minute per IP)
    rate_limit_per_minute: int = 30

    # MLflow — local file URI by default (no server required)
    # Override with http://localhost:5000 when running mlflow ui separately
    mlflow_tracking_uri: str = "./mlruns"
    mlflow_experiment_name: str = "visionai"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    @property
    def det_speed_path(self) -> Path:
        return self.models_dir / self.det_speed_model

    @property
    def det_accuracy_path(self) -> Path:
        return self.models_dir / self.det_accuracy_model

    @property
    def cls_speed_path(self) -> Path:
        return self.models_dir / self.cls_speed_model

    @property
    def cls_accuracy_path(self) -> Path:
        return self.models_dir / self.cls_accuracy_model

    @property
    def segment_path(self) -> Path:
        return self.models_dir / self.segment_model


settings = Settings()
