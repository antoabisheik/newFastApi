import cv2
import base64
import numpy as np
import asyncio
import websockets
import json

async def receive_frames(websocket):
    print("Inside functions")
    async for message in websocket:
        try:
            # print(message)
            data = json.loads(message)
            print(data['reid_result'])
            print(data['camera_id'])
            print(data['entry_index'])

            frame_b64 = data.get("frame", None)


            if frame_b64 is None:
                print("No frame")
                continue


            missing_padding = len(frame_b64) % 4
            if missing_padding:
                frame_b64 += "=" * (4- missing_padding)
            
            jpg=base64.b64decode(frame_b64)

            np_arr = np.frombuffer(jpg,np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if frame is None:
                continue

            cv2.imshow("recieved", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        except Exception as e:
            print(e)

async def main():
    async with websockets.serve(receive_frames, "0.0.0.0", 8765, max_size=None):
        print("started collection")
        await asyncio.Future()
        


asyncio.run(main())