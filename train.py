"""Train CSA with an explicitly supplied checkpoint-selection split."""
import argparse, json, time
from pathlib import Path
import torch
from timm.loss import LabelSmoothingCrossEntropy
from model import resnet18
from data import make_loader
from scheduler import make_scheduler


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            count += y.numel()
            loss_sum += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return {'loss': loss_sum/count, 'accuracy': correct/count, 'seconds': time.perf_counter()-start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-dir', required=True)
    parser.add_argument('--selection-dir', required=True, help='Independent validation set recommended; original protocol used test set here.')
    parser.add_argument('--output', default='outputs')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--data-parallel', action='store_true')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train = make_loader(args.train_dir, True, args.batch_size)
    selection = make_loader(args.selection_dir, False, args.batch_size)
    model = resnet18(num_classes=5).to(device)
    if args.data_parallel:
        if torch.cuda.device_count() < 2: raise ValueError('Two or more CUDA GPUs required')
        model = torch.nn.DataParallel(model)
    criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9,0.95), weight_decay=0.01)
    scheduler = make_scheduler(optimizer,args.epochs)
    out = Path(args.output); out.mkdir(parents=True,exist_ok=True)
    best = -1; history = []
    # Original script seeds PyTorch only, after initialization.
    torch.manual_seed(7)
    for epoch in range(args.epochs):
        lr = optimizer.param_groups[0]['lr']
        a = run_epoch(model,train,criterion,device,optimizer)
        scheduler.step()
        b = run_epoch(model,selection,criterion,device)
        record = {'epoch':epoch,'lr':lr,'train':a,'selection':b}
        history.append(record); print(record)
        # Original protocol overwrites on ties (later epoch).
        if b['accuracy'] >= best:
            best = b['accuracy']
            torch.save(model.state_dict(),out/'checkpoint.pth')
        (out/'history.json').write_text(json.dumps(history,indent=2))

if __name__ == '__main__': main()
