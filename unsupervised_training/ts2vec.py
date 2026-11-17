"""TS2Vec: representações de séries temporais aprendidas sem labels (aprendizagem contrastiva).

Baseado em Yue et al., "TS2Vec: Towards Universal Representation of Time Series" (AAAI 2022),
https://github.com/zhihanyue/ts2vec, adaptado às sequências do 03_limpeza:

- cada sequência tem uma máscara (1 = dado real); os passos sem dados entram a 0 no encoder e ficam de fora
  do pooling final;
- os recortes aleatórios do treino ficam dentro da parte com dados de cada sequência (o original deixava os
  índices negativos "dar a volta" à série);
- `canais_dropout`: canais que, no treino, são apagados ao acaso em cada vista, de forma independente (ex.: OBD).
  Assim parte dos pares positivos são "a mesma janela com OBD" e "sem OBD", e o modelo aprende a mesma
  representação com e sem esses canais, em vez de separar os carros com OBD dos que não têm.
- `aumento`: uma transformação aplicada no treino a cada vista, de forma independente (ex.: `Reamostragem`, que
  simula um GPS que regista de poucos em poucos segundos). Mesma ideia: o modelo fica igual com e sem ela.

Ideia: duas vistas sobrepostas da mesma sequência (recortes diferentes + máscara aleatória no espaço latente)
têm de dar a mesma representação nos instantes comuns, e representações diferentes das outras sequências do
batch (contraste entre instâncias) e dos outros instantes da mesma sequência (contraste temporal), a várias
escalas (max pooling sucessivo). No fim cada sequência é resumida num vetor (max pooling no tempo) que vai
para o clustering.
"""

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


## ENCODER: PROJEÇÃO + CONVOLUÇÕES DILATADAS COM RESIDUAIS

class SamePadConv(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, dilation=1):
        super().__init__()
        campo = (kernel_size - 1) * dilation + 1
        self.conv = nn.Conv1d(c_in, c_out, kernel_size, padding=campo // 2, dilation=dilation)
        self.remove = 1 if campo % 2 == 0 else 0

    def forward(self, x):
        out = self.conv(x)
        return out[:, :, :-self.remove] if self.remove else out


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, dilation, final=False):
        super().__init__()
        self.conv1 = SamePadConv(c_in, c_out, kernel_size, dilation)
        self.conv2 = SamePadConv(c_out, c_out, kernel_size, dilation)
        self.projector = nn.Conv1d(c_in, c_out, 1) if c_in != c_out or final else None

    def forward(self, x):
        residual = x if self.projector is None else self.projector(x)
        x = self.conv2(F.gelu(self.conv1(F.gelu(x))))
        return x + residual


class TSEncoder(nn.Module):
    def __init__(self, n_canais, dim_saida=128, dim_oculta=64, profundidade=6, p_mascara=0.5, dropout=0.1):
        super().__init__()
        self.input_fc = nn.Linear(n_canais, dim_oculta)
        canais = [dim_oculta] * profundidade + [dim_saida]
        self.blocos = nn.Sequential(*[ConvBlock(canais[i - 1] if i else dim_oculta, canais[i], 3, 2 ** i,
                                                final=(i == len(canais) - 1)) for i in range(len(canais))])
        self.dropout = nn.Dropout(dropout)
        self.p_mascara = p_mascara

    def forward(self, x, mask):                    # x: (B, T, C), mask: (B, T) bool
        h = self.input_fc(x)
        m = mask
        if self.training and self.p_mascara > 0:   # timestamp masking (binomial) no espaço latente
            m = m & (torch.rand(m.shape, device=m.device) > self.p_mascara)
        h = h * m.unsqueeze(-1)
        h = self.blocos(h.transpose(1, 2)).transpose(1, 2)
        return self.dropout(h)                     # (B, T, dim_saida)


## PERDA CONTRASTIVA HIERÁRQUICA

def _contraste_instancias(z1, z2):
    B = z1.size(0)
    if B == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=0).transpose(0, 1)          # T x 2B x C
    sim = torch.matmul(z, z.transpose(1, 2))                # T x 2B x 2B
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1] + torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    i = torch.arange(B, device=z1.device)
    return (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2


def _contraste_temporal(z1, z2):
    T = z1.size(1)
    if T == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=1)                          # B x 2T x C
    sim = torch.matmul(z, z.transpose(1, 2))                # B x 2T x 2T
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1] + torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    t = torch.arange(T, device=z1.device)
    return (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2


def perda_hierarquica(z1, z2, alpha=0.5):
    perda, n = z1.new_tensor(0.0), 0
    while z1.size(1) > 1:
        perda = perda + alpha * _contraste_instancias(z1, z2) + (1 - alpha) * _contraste_temporal(z1, z2)
        n += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
    if z1.size(1) == 1:
        perda = perda + alpha * _contraste_instancias(z1, z2)
        n += 1
    return perda / n


## RECORTES ALEATÓRIOS (DENTRO DA PARTE COM DADOS DE CADA SEQUÊNCIA)

def _recorta(x, m, inicio, n):
    """Linhas de x / m de inicio[i] a inicio[i] + n; fora da sequência fica 0 / máscara False."""
    idx = inicio[:, None] + torch.arange(n, device=x.device)[None]
    fora = (idx < 0) | (idx >= x.size(1))
    idx = idx.clamp(0, x.size(1) - 1)
    linhas = torch.arange(x.size(0), device=x.device)[:, None]
    return x[linhas, idx] * ~fora[..., None], m[linhas, idx] & ~fora


def _duas_vistas(x, m, comp, rng):
    """Duas vistas sobrepostas (como no TS2Vec), com o comprimento da mais curta sequência do batch."""
    ts_l = int(comp.min())
    crop_l = int(rng.integers(2, ts_l + 1))
    crop_left = int(rng.integers(ts_l - crop_l + 1))
    crop_right = crop_left + crop_l
    crop_eleft = int(rng.integers(crop_left + 1))
    crop_eright = int(rng.integers(crop_right, ts_l + 1))
    ## DESLOCAMENTO POR SEQUÊNCIA, SEMPRE DENTRO DO SEU COMPRIMENTO
    desl = torch.as_tensor(rng.integers(-crop_eleft, comp.cpu().numpy() - crop_eright + 1), device=x.device)
    v1 = _recorta(x, m, desl + crop_eleft, crop_right - crop_eleft)
    v2 = _recorta(x, m, desl + crop_left, crop_eright - crop_left)
    return v1, v2, crop_l


## AUMENTO PARA O TRÁFEGO: AMOSTRAGEM IRREGULAR DO GPS

class Reamostragem:
    """Simula um GPS que regista de G em G segundos (G ao acaso entre 1 e gap_max, em cada passo) e volta a
    interpolar na grelha de 1 s, como o 03_limpeza faz com os buracos.

    Porquê: o veh02 regista a cada 2-8 s e os outros a cada 1 s. Na grelha de 1 s a velocidade do veh02 fica
    linear aos bocados e a aceleração em degraus, e o primeiro treino completo aprendeu isso (clusters só do veh02,
    NMI com o veículo 0.23). Aplicado a cada vista à parte, parte dos pares positivos são "a janela a 1 s" e "a
    mesma janela reamostrada", e o modelo deixa de distinguir os carros pela forma como a caixa regista.

    Os canais contínuos são interpolados; a aceleração longitudinal e o `parado` são recalculados a partir da
    velocidade interpolada (com a normalização do 03_limpeza). Os passos sem dados (máscara 0) e os vizinhos
    deles nunca são mexidos.
    """

    CONTINUOS = ["speed_kmh", "racio_limite", "rpm", "engine_load_pct", "speed_obd_kmh"]

    def __init__(self, canais, media_std, gap_max=8, p=0.5, parado_kmh=3, acc_max=8, z_max=10):
        self.i_vel, self.i_acc, self.i_par = (canais.index(c) for c in ["speed_kmh", "accel_long_ms2", "parado"])
        self.i_cont = [canais.index(c) for c in self.CONTINUOS if c in canais]
        (self.m_vel, self.s_vel), (self.m_acc, self.s_acc) = media_std["speed_kmh"], media_std["accel_long_ms2"]
        self.gap_max, self.p, self.parado_kmh, self.acc_max, self.z_max = gap_max, p, parado_kmh, acc_max, z_max

    def __call__(self, x, m):
        B, T, C = x.shape
        dev = x.device
        aplica = torch.rand(B, 1, device=dev) < self.p
        ## PASSOS GUARDADOS: 0, 0 + G1, 0 + G1 + G2, ... (OS QUE PASSAM DO FIM VÃO PARA O ÚLTIMO)
        gaps = torch.randint(1, self.gap_max + 1, (B, T), device=dev)
        pos = (torch.cumsum(gaps, 1) - gaps[:, :1]).clamp(max=T - 1)
        guarda = torch.zeros(B, T, dtype=torch.bool, device=dev).scatter_(1, pos, True)
        ## NUNCA INTERPOLAR ATRAVÉS DE PASSOS SEM DADOS: ESSES E OS VIZINHOS (E AS PONTAS) FICAM
        sem = ~m
        borda = F.pad(sem[:, :-1], (1, 0), value=True) | F.pad(sem[:, 1:], (0, 1), value=True)
        guarda = guarda | sem | borda | ~aplica

        t = torch.arange(T, device=dev).expand(B, T)
        ant = torch.where(guarda, t, torch.zeros_like(t)).cummax(1).values
        seg = torch.where(guarda, t, torch.full_like(t, T - 1)).flip(1).cummin(1).values.flip(1)
        w = ((t - ant) / (seg - ant).clamp(min=1)).unsqueeze(-1).to(x.dtype)
        xa = torch.gather(x, 1, ant.unsqueeze(-1).expand(-1, -1, C))
        xs = torch.gather(x, 1, seg.unsqueeze(-1).expand(-1, -1, C))
        y = x.clone()
        y[:, :, self.i_cont] = (xa + w * (xs - xa))[:, :, self.i_cont]

        ## DERIVADOS DA VELOCIDADE, COMO NO 03_limpeza (SÓ ONDE HÁ DADOS NO PASSO E NO ANTERIOR)
        vel = y[:, :, self.i_vel] * self.s_vel + self.m_vel
        acc = (torch.diff(vel, dim=1) / 3.6).clamp(-self.acc_max, self.acc_max)
        acc = ((acc - self.m_acc) / self.s_acc).clamp(-self.z_max, self.z_max)
        ok = m[:, 1:] & m[:, :-1]
        y[:, 1:, self.i_acc] = torch.where(ok, acc, x[:, 1:, self.i_acc])
        y[:, :, self.i_par] = torch.where(m, (vel <= self.parado_kmh).to(x.dtype), x[:, :, self.i_par])
        return torch.where(aplica.unsqueeze(-1), y, x)


## MODELO

class TS2Vec:
    def __init__(self, n_canais, dim_saida=128, dim_oculta=64, profundidade=6, lr=1e-3, batch_size=64,
                 canais_dropout=(), p_canais_dropout=0.5, aumento=None, device=None, seed=42):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.lr = lr
        self.net = TSEncoder(n_canais, dim_saida, dim_oculta, profundidade).to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr)
        self.batch_size = batch_size
        self.canais_dropout = list(canais_dropout)
        self.p_canais_dropout = p_canais_dropout
        self.aumento = aumento              # só no treino; não é guardado com o modelo
        self.config =dict(n_canais=n_canais, dim_saida=dim_saida, dim_oculta=dim_oculta, profundidade=profundidade)
        self.historico = []

    @staticmethod
    def _comprimentos(mask):
        """Comprimento útil = até ao último passo com dados."""
        tem = mask.any(axis=1)
        ultimo = mask.shape[1] - np.argmax(mask[:, ::-1], axis=1)
        return np.where(tem, ultimo, 0)

    def _batches(self, comp, baralhar):
        """Batches de sequências de comprimento parecido (os recortes usam o comprimento mínimo do batch)."""
        ordem = np.argsort(comp + (self.rng.random(len(comp)) if baralhar else 0), kind="stable")
        lotes = [ordem[i:i + self.batch_size] for i in range(0, len(ordem), self.batch_size)]
        if baralhar:
            self.rng.shuffle(lotes)
        return [l for l in lotes if len(l) > 1]

    def _apaga_canais(self, x):
        """Apaga os canais de canais_dropout numa fração das sequências (cada vista à parte)."""
        apaga = torch.rand(x.size(0), 1, 1, device=x.device) < self.p_canais_dropout
        x = x.clone()
        x[:, :, self.canais_dropout] = x[:, :, self.canais_dropout] * ~apaga
        return x

    def _perda_batch(self, x, m, comp):
        (x1, m1), (x2, m2), crop_l = _duas_vistas(x, m, comp, self.rng)
        if self.aumento is not None and self.net.training:
            x1, x2 = self.aumento(x1, m1), self.aumento(x2, m2)
        if self.canais_dropout and self.net.training:
            ## INDEPENDENT PER VIEW: SOME POSITIVE PAIRS ARE "WITH OBD" VS "WITHOUT OBD", SO THE REPRESENTATION
            ## HAS TO BE THE SAME WITH AND WITHOUT THOSE CHANNELS
            x1, x2 = self._apaga_canais(x1), self._apaga_canais(x2)
        z1 = self.net(x1, m1)[:, -crop_l:]
        z2 = self.net(x2, m2)[:, :crop_l]
        return perda_hierarquica(z1, z2)

    def _epoca(self, X, M, comp, treinar):
        self.net.train(treinar)
        total, n = 0.0, 0
        for idx in self._batches(comp, baralhar=treinar):
            x = torch.as_tensor(X[idx], device=self.device)
            m = torch.as_tensor(M[idx], device=self.device)
            c = torch.as_tensor(comp[idx], device=self.device)
            with torch.set_grad_enabled(treinar):
                perda = self._perda_batch(x, m, c)
            if treinar:
                self.opt.zero_grad()
                perda.backward()
                self.opt.step()
            total, n = total + perda.item() * len(idx), n + len(idx)
        return total / max(n, 1)

    def fit(self, X, M, X_val=None, M_val=None, epocas=50, paciencia=8, lr_min_frac=0.01, verbose=True):
        """Treina com early stopping na perda contrastiva de validação (sequências de sessões não vistas).

        O learning rate desce de lr até lr * lr_min_frac ao longo das épocas (cosine annealing)."""
        comp, comp_val = self._comprimentos(M), (self._comprimentos(M_val) if X_val is not None else None)
        ok = comp >= 2
        X, M, comp = X[ok], M[ok], comp[ok]
        melhor, melhor_estado, sem_melhorar = np.inf, None, 0
        agenda = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=epocas, eta_min=self.lr * lr_min_frac)
        for ep in range(1, epocas + 1):
            t0 = time.time()
            perda = self._epoca(X, M, comp, treinar=True)
            perda_val = np.nan
            if X_val is not None:
                estado_rng = self.rng.bit_generator.state
                self.rng = np.random.default_rng(1234)      # os mesmos recortes de validação em todas as épocas
                okv = comp_val >= 2
                perda_val = self._epoca(X_val[okv], M_val[okv], comp_val[okv], treinar=False)
                self.rng.bit_generator.state = estado_rng
            agenda.step()
            self.historico.append((ep, perda, perda_val))
            if verbose:
                print(f"época {ep:3d} | perda {perda:.4f} | val {perda_val:.4f} | lr {agenda.get_last_lr()[0]:.2e} | "
                      f"{time.time() - t0:.0f} s", flush=True)
            alvo = perda_val if X_val is not None else perda
            if alvo < melhor - 1e-4:
                melhor, sem_melhorar = alvo, 0
                melhor_estado = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                sem_melhorar += 1
                if sem_melhorar >= paciencia:
                    if verbose:
                        print(f"early stopping: {paciencia} épocas sem melhorar (melhor {melhor:.4f})")
                    break
        if melhor_estado is not None:
            self.net.load_state_dict(melhor_estado)
        return self.historico

    @torch.no_grad()
    def encode(self, X, M, batch_size=512):
        """Um vetor por sequência: max pooling no tempo, só nos passos com dados."""
        self.net.eval()
        saida = []
        for i in range(0, len(X), batch_size):
            x = torch.as_tensor(X[i:i + batch_size], device=self.device)
            m = torch.as_tensor(M[i:i + batch_size], device=self.device)
            z = self.net(x, m).masked_fill(~m.unsqueeze(-1), -np.inf).max(dim=1).values
            saida.append(torch.nan_to_num(z, neginf=0.0).cpu().numpy())
        return np.concatenate(saida)

    @torch.no_grad()
    def encode_perturbado(self, X, M, aumento=None, batch_size=512, seed=0):
        """Como o encode, mas com as perturbações a que o encoder foi treinado para ser indiferente: a máscara
        aleatória de instantes e o dropout (net em modo treino), os canais de canais_dropout apagados ao acaso e, se
        dado, o aumento (ex.: Reamostragem). Sem recortes. O 05_clusters usa-o para calibrar a confiança: uma janela
        que muda de classe com isto está perto da fronteira entre clusters."""
        torch.manual_seed(seed)
        self.net.train(True)
        saida = []
        try:
            for i in range(0, len(X), batch_size):
                x = torch.as_tensor(X[i:i + batch_size], device=self.device)
                m = torch.as_tensor(M[i:i + batch_size], device=self.device)
                if aumento is not None:
                    x = aumento(x, m)
                if self.canais_dropout:
                    x = self._apaga_canais(x)
                z = self.net(x, m).masked_fill(~m.unsqueeze(-1), -np.inf).max(dim=1).values
                saida.append(torch.nan_to_num(z, neginf=0.0).cpu().numpy())
        finally:
            self.net.eval()
        return np.concatenate(saida)

    def save(self, caminho, **extra):
        torch.save({"config": self.config, "canais_dropout": self.canais_dropout, "historico": self.historico,
                    "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()}, **extra}, caminho)

    @classmethod
    def load(cls, caminho, device=None):
        d = torch.load(caminho, map_location="cpu", weights_only=False)
        modelo = cls(**d["config"], device=device)
        modelo.net.load_state_dict(d["state_dict"])
        modelo.historico = d["historico"]
        modelo.canais_dropout = list(d.get("canais_dropout", []))     # para o encode_perturbado
        return modelo, d
