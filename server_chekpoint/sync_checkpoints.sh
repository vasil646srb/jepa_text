#!/bin/bash
# sync_checkpoints.sh - скачивает последний чекпоинт раз в час

# Проверка аргументов
if [ $# -eq 0 ]; then
    echo "Использование: $0 'ssh user@host -p port'"
    echo "Пример: $0 'ssh root@n1.de.clorecloud.net -p 1392'"
    exit 1
fi

SSH_CMD="$1"
LOCAL_DIR="./checkpoints"
REMOTE_DIR="/root/jepa_text/checkpoints"

# Создаем локальную директорию
mkdir -p "$LOCAL_DIR"

# Парсим SSH команду
HOST=$(echo "$SSH_CMD" | grep -oP '(?<=\s)[^@\s]+@[^@\s]+(?=\s|$)' | head -1)
PORT=$(echo "$SSH_CMD" | grep -oP '(?<=-p\s)\d+' || echo "22")

if [ -z "$HOST" ]; then
    echo "❌ Не удалось распарсить SSH команду: $SSH_CMD"
    exit 1
fi

echo "🔧 Настройки:"
echo "   SSH: $HOST"
echo "   Port: $PORT"
echo "   Remote: $REMOTE_DIR"
echo "   Local: $LOCAL_DIR"
echo ""

# Бесконечный цикл
while true; do
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "🔄 $(date '+%Y-%m-%d %H:%M:%S') - Проверка чекпоинтов"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    # Находим последний чекпоинт на сервере
    LATEST=$(ssh -p "$PORT" -o ConnectTimeout=10 -o StrictHostKeyChecking=no "$HOST" \
        "ls -t $REMOTE_DIR/*.pt 2>/dev/null | head -1")
    
    if [ -z "$LATEST" ]; then
        echo "⚠️  Чекпоинты не найдены на сервере"
        echo "💤 Ожидание 1 час..."
        sleep 3600
        continue
    fi
    
    FILENAME=$(basename "$LATEST")
    LOCAL_PATH="$LOCAL_DIR/$FILENAME"
    
    # Проверяем, не скачан ли уже
    if [ -f "$LOCAL_PATH" ]; then
        echo "✅ Чекпоинт уже скачан: $FILENAME"
        echo "💤 Ожидание 1 час..."
        sleep 3600
        continue
    fi
    
    # Скачиваем
    echo "📥 Скачиваю: $FILENAME"
    scp -P "$PORT" -o ConnectTimeout=10 -o StrictHostKeyChecking=no \
        "$HOST:$LATEST" "$LOCAL_PATH"
    
    if [ $? -eq 0 ]; then
        SIZE=$(du -h "$LOCAL_PATH" | cut -f1)
        echo "✅ Успешно скачано: $FILENAME ($SIZE)"
    else
        echo "❌ Ошибка скачивания"
        rm -f "$LOCAL_PATH"
    fi
    
    echo ""
    echo "💤 Ожидание 1 час..."
    sleep 3600
done
