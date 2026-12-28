import lightning as L
import segmentation_models_pytorch as smp
import torch
from torch import nn


THRESHOLDS = torch.arange(0.30, 0.951, 0.05) #progi validation




class CrackSegModel(L.LightningModule):
    def __init__(self, arch: str = "Unet", encoder: str = "resnet34", lr: float = 3e-4):
        super().__init__()
        self.save_hyperparameters()                       # arch/encoder/lr trafią do checkpointu i logów

        self.net = smp.create_model(arch, encoder_name=encoder, encoder_weights="imagenet",
                                    in_channels=3, classes=1)
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)   #strata Dice based on IoU
        self.bce = nn.BCEWithLogitsLoss() # strata Binarna entropia krzyżowa z logitów
        self._stats = {}                                  # stage -> sumy TP/FP/FN dla każdego progu w bieżącej epoce

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def training_step(self, batch, batch_idx):
        img, mask = batch
        logits = self.net(img)
        loss = self.dice(logits, mask)+ self.bce(logits, mask)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss


    def _shared_eval(self, batch, stage: str):
        """Wspólna logika walidacji i testu - różni się tylko przedrostkiem metryk (val/ albo test/)."""
        img, mask = batch
        logits = self(img)
        loss = self.dice(logits, mask) + self.bce(logits, mask)
        prob = logits.sigmoid()

        tp, fp, fn, tn = smp.metrics.get_stats(prob, mask.long(), mode="binary", threshold=0.5)
        self.log(f"{stage}/loss", loss, on_epoch=True, prog_bar=True)
        self.log(f"{stage}/dice", smp.metrics.f1_score(tp, fp, fn, tn, reduction="micro"), on_epoch=True, prog_bar=True)
        self.log(f"{stage}/iou", smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro"), on_epoch=True)
        self._accumulate(prob.float().detach(), mask, stage)   # TP/FP/FN dla wielu progów


    def _accumulate(self, prob: torch.Tensor, target: torch.Tensor, stage: str) -> None:
        '''dodaje TP/FP/FN dla wszystkich progów naraz (zliczane na całym zbiorze, nie średnia z batchy)'''
        thr = THRESHOLDS.to(prob.device)[:, None]                 # (T, 1)
        p = prob.reshape(1, -1)                                   # (1, N)
        t = target.reshape(1, -1) > 0.5                           # (1, N)
        pred = p > thr                                            # (T, N)
        tp = (pred & t).sum(1)
        fp = (pred & ~t).sum(1)
        fn = (~pred & t).sum(1)
        if stage not in self._stats:
            self._stats[stage] = [torch.zeros_like(tp) for _ in range(3)]
        for acc, v in zip(self._stats[stage], (tp, fp, fn)):
            acc += v

    def _log_thresholds(self, stage: str) -> None:
        '''Dice dla każdego progu z sum całej epoki + najlepszy próg'''
        if stage not in self._stats:
            return
        tp, fp, fn = (s.double() for s in self._stats.pop(stage))
        dice = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
        best = int(dice.argmax())
        self.log(f"{stage}/dice_best", dice[best].float())
        self.log(f"{stage}/best_thr", float(THRESHOLDS[best]))
        for t_, d in zip(THRESHOLDS.tolist(), dice.tolist()):
            self.log(f"{stage}/dice_t{t_:.2f}", d)

    def validation_step(self, batch, batch_idx):
        self._shared_eval(batch, "val")

    def test_step(self, batch, batch_idx):
        self._shared_eval(batch, "test")


    def on_validation_epoch_end(self):
        self._log_thresholds("val")

    def on_test_epoch_end(self):
        self._log_thresholds("test")

    def configure_optimizers(self):
        '''doana cosiunowy spadek lr na podstawie obserwacji'''
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=self.trainer.max_epochs,  # lr schodzi do minimum dokładnie w ostatniej epoce
            eta_min=self.hparams.lr * 0.01,  # minimum = 1% lr początkowego
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}

