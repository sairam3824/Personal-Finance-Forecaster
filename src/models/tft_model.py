from __future__ import annotations

import pandas as pd

from models.base import baseline_forecast, make_future_dates, residual_sigma


class TFTForecaster:
    def fit_predict(self, history: pd.DataFrame, horizon: int = 6) -> pd.DataFrame:
        history = history.sort_values("ds").reset_index(drop=True)
        if len(history) < 18:
            return baseline_forecast(history, horizon)

        try:
            import lightning.pytorch as pl
            import torch
            from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
            from pytorch_forecasting.data import GroupNormalizer
        except ModuleNotFoundError:
            return baseline_forecast(history, horizon)

        try:
            working = history.copy()
            working["time_idx"] = range(len(working))
            working["series"] = "personal_finance"
            working["month"] = working["ds"].dt.month.astype(int)

            max_encoder_length = 12
            max_prediction_length = horizon

            training = TimeSeriesDataSet(
                working,
                time_idx="time_idx",
                target="y",
                group_ids=["series"],
                max_encoder_length=max_encoder_length,
                max_prediction_length=max_prediction_length,
                static_categoricals=["series"],
                time_varying_known_reals=["time_idx", "month"],
                time_varying_unknown_reals=["y"],
                target_normalizer=GroupNormalizer(groups=["series"]),
                allow_missing_timesteps=True,
            )

            train_loader = training.to_dataloader(train=True, batch_size=8, num_workers=0)
            model = TemporalFusionTransformer.from_dataset(
                training,
                hidden_size=16,
                attention_head_size=1,
                hidden_continuous_size=8,
                dropout=0.1,
                learning_rate=0.03,
            )
            trainer = pl.Trainer(
                max_epochs=6,
                accelerator="auto",
                enable_checkpointing=False,
                logger=False,
                enable_model_summary=False,
            )
            trainer.fit(model, train_loader)

            decoder_dates = make_future_dates(history, horizon)
            decoder = pd.DataFrame(
                {
                    "ds": decoder_dates,
                    "time_idx": range(len(working), len(working) + horizon),
                    "series": "personal_finance",
                    "month": decoder_dates.month.astype(int),
                    "y": [0.0] * horizon,
                }
            )
            prediction_df = pd.concat([working, decoder], ignore_index=True)
            prediction_data = TimeSeriesDataSet.from_dataset(
                training,
                prediction_df,
                predict=True,
                stop_randomization=True,
            )
            prediction_loader = prediction_data.to_dataloader(train=False, batch_size=8, num_workers=0)
            raw_predictions = model.predict(prediction_loader)
            if isinstance(raw_predictions, tuple):
                raw_predictions = raw_predictions[0]
            values = raw_predictions.detach().cpu().numpy().reshape(-1)[-horizon:]
            sigma = residual_sigma(history["y"])

            rows = []
            for date, yhat in zip(decoder_dates, values, strict=True):
                yhat = max(float(yhat), 0.0)
                rows.append(
                    {
                        "ds": date,
                        "yhat": yhat,
                        "yhat_lower": max(yhat - 1.28 * sigma, 0.0),
                        "yhat_upper": yhat + 1.28 * sigma,
                    }
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return pd.DataFrame(rows)
        except Exception:
            return baseline_forecast(history, horizon)
