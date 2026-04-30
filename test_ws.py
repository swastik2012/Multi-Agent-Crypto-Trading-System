import asyncio
import websockets
import json

async def test():
    async with websockets.connect('ws://localhost:8000/ws') as ws:
        msg = await ws.recv()
        data = json.loads(msg)
        print(json.dumps(data.get('portfolio', {}).get('performance'), indent=2))
        
asyncio.run(test())
