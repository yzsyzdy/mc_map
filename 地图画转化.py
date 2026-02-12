import cv2
import numpy as np
from PIL import Image
import os
import json
from tqdm import tqdm
import argparse
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
import multiprocessing
from pathlib import Path

class MinecraftMapArtConverter:
    def __init__(self):
        # Minecraft地图颜色调色板 (来自我的世界基岩版/Java版1.12+)
        self.minecraft_colors = [
            (127, 178, 56, "绿色"),      # 0
            (247, 233, 163, "淡灰色"),    # 1
            (199, 199, 199, "灰色"),      # 2
            (255, 0, 0, "红色"),          # 3
            (160, 160, 255, "蓝色"),      # 4
            (167, 167, 167, "深灰色"),    # 5
            (0, 124, 0, "深绿色"),        # 6
            (255, 255, 255, "白色"),      # 7
            (164, 168, 184, "淡蓝色"),    # 8
            (151, 109, 77, "棕色"),       # 9
            (112, 112, 112, "深灰色"),    # 10
            (64, 64, 255, "亮蓝色"),      # 11
            (143, 119, 72, "棕色"),       # 12
            (255, 252, 245, "白色"),      # 13
            (216, 127, 51, "橙色"),       # 14
            (178, 76, 216, "紫色"),       # 15
            (102, 153, 216, "淡蓝色"),    # 16
            (229, 229, 51, "黄色"),       # 17
            (127, 204, 25, "亮绿色"),     # 18
            (242, 127, 165, "粉色"),      # 19
            (76, 76, 76, "深灰色"),       # 20
            (153, 153, 153, "灰色"),      # 21
            (76, 127, 153, "青色"),       # 22
            (127, 63, 178, "紫色"),       # 23
            (51, 76, 178, "深蓝色"),      # 24
            (102, 76, 51, "深棕色"),      # 25
            (102, 127, 51, "橄榄绿"),     # 26
            (153, 51, 51, "深红色"),      # 27
            (25, 25, 25, "黑色"),         # 28
            (250, 238, 77, "金色"),       # 29
            (92, 219, 213, "海蓝色"),     # 30
            (74, 128, 255, "蓝色"),       # 31
            (33, 33, 33, "黑色"),         # 32
            (0, 217, 58, "绿色"),         # 33
            (129, 86, 49, "棕色"),        # 34
            (112, 2, 0, "深红色"),        # 35
            (209, 177, 161, "淡棕色"),    # 36
            (159, 82, 36, "棕色"),        # 37
            (149, 87, 61, "棕色"),        # 38
            (112, 108, 138, "紫色"),      # 39
            (186, 133, 36, "金色"),       # 40
            (103, 117, 53, "橄榄绿"),     # 41
            (160, 77, 78, "红色"),        # 42
            (57, 41, 35, "深棕色"),       # 43
            (135, 107, 98, "棕色"),       # 44
            (87, 92, 92, "深灰色"),       # 45
            (122, 73, 88, "紫红色"),      # 46
            (76, 62, 92, "深紫色"),       # 47
            (76, 50, 35, "深棕色"),       # 48
            (76, 82, 42, "橄榄绿"),       # 49
            (142, 60, 46, "红色"),        # 50
            (37, 22, 16, "黑色"),         # 51
            (189, 48, 49, "红色"),        # 52
            (148, 132, 70, "橄榄绿"),     # 53
            (92, 25, 29, "深红色"),       # 54
            (22, 126, 134, "深青色"),     # 55
            (86, 44, 62, "紫红色"),       # 56
            (20, 180, 133, "翠绿色"),     # 57
            (100, 100, 100, "灰色"),      # 58
            (255, 255, 255, "白色"),      # 59
        ]
        
        # 预计算颜色距离缓存
        self.color_cache = {}
        
    def find_closest_color(self, rgb):
        """找到最接近的Minecraft颜色（带缓存）"""
        rgb_key = tuple(rgb[:3])
        if rgb_key in self.color_cache:
            return self.color_cache[rgb_key]
        
        min_distance = float('inf')
        best_color_index = 0
        
        for i, mc_color in enumerate(self.minecraft_colors):
            distance = sum((rgb[j] - mc_color[j]) ** 2 for j in range(3))
            if distance < min_distance:
                min_distance = distance
                best_color_index = i
                
        self.color_cache[rgb_key] = best_color_index
        return best_color_index
    
    def resize_image(self, image, max_width=128, max_height=128, keep_aspect_ratio=True):
        """调整图片大小以适应Minecraft地图限制"""
        h, w = image.shape[:2]
        
        if keep_aspect_ratio:
            ratio = min(max_width/w, max_height/h)
            new_width = int(w * ratio)
            new_height = int(h * ratio)
        else:
            new_width = max_width
            new_height = max_height
            
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        return image
    
    def frame_to_map_colors(self, frame, output_size=(128, 128), dither=True):
        """将单帧转换为Minecraft地图颜色"""
        # 调整大小
        frame = self.resize_image(frame, output_size[0], output_size[1], True)
        
        # 转换为PIL图像
        pil_image = Image.fromarray(frame)
        
        if dither:
            # 使用抖动算法
            pal_image = Image.new('P', (1, 1))
            palette = []
            for color in self.minecraft_colors:
                palette.extend(color[:3])
            palette.extend([0, 0, 0] * (256 - len(self.minecraft_colors)))
            pal_image.putpalette(palette)
            
            dithered = pil_image.quantize(palette=pal_image, dither=Image.FLOYDSTEINBERG)
            result = np.array(dithered.convert('RGB'))
            color_map = np.array(dithered)
        else:
            # 直接匹配颜色
            h, w = frame.shape[:2]
            result = np.zeros((h, w, 3), dtype=np.uint8)
            color_map = np.zeros((h, w), dtype=np.int32)
            
            for i in range(h):
                for j in range(w):
                    color_index = self.find_closest_color(frame[i, j])
                    color_map[i, j] = color_index
                    result[i, j] = self.minecraft_colors[color_index][:3]
        
        return result, color_map

class VideoProcessor:
    def __init__(self, converter, max_workers=None):
        self.converter = converter
        self.max_workers = max_workers or multiprocessing.cpu_count()
        self.frame_queue = Queue()
        self.result_queue = Queue()
        
    def process_frame_worker(self, frame_data):
        """单帧处理工作线程"""
        frame_idx, frame, output_size, dither = frame_data
        try:
            result, color_map = self.converter.frame_to_map_colors(
                frame, output_size, dither
            )
            return (frame_idx, result, color_map)
        except Exception as e:
            print(f"❌ 处理帧 {frame_idx} 失败: {e}")
            return None
    
    def extract_frames(self, video_path, sample_rate=1, max_frames=None):
        """提取视频帧"""
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📹 视频信息:")
        print(f"   总帧数: {total_frames}")
        print(f"   FPS: {fps:.2f}")
        print(f"   分辨率: {width}x{height}")
        print(f"   采样率: 每 {sample_rate} 帧")
        
        frame_count = 0
        saved_count = 0
        
        pbar = tqdm(total=total_frames if not max_frames else min(total_frames, max_frames * sample_rate),
                   desc="提取视频帧", unit="帧")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % sample_rate == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append((saved_count, frame_rgb))
                saved_count += 1
                
                if max_frames and saved_count >= max_frames:
                    break
            
            frame_count += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        
        print(f"✅ 已提取 {len(frames)} 帧")
        return frames, fps / sample_rate
    
    def process_video(self, video_path, output_path, output_size=(128, 128), 
                     dither=True, sample_rate=1, max_frames=None, show_preview=False):
        """处理整个视频（多线程）"""
        print(f"\n🎬 开始处理视频: {video_path}")
        print(f"   输出尺寸: {output_size[0]}x{output_size[1]}")
        print(f"   线程数: {self.max_workers}")
        print(f"   抖动算法: {'开启' if dither else '关闭'}")
        
        # 提取帧
        frames, output_fps = self.extract_frames(video_path, sample_rate, max_frames)
        
        if not frames:
            raise ValueError("没有提取到任何帧")
        
        # 准备处理任务
        tasks = []
        for frame_idx, frame in frames:
            tasks.append((frame_idx, frame, output_size, dither))
        
        # 多线程处理帧
        print(f"\n🔄 使用 {self.max_workers} 个线程处理帧...")
        processed_frames = {}
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(self.process_frame_worker, task) for task in tasks]
            
            pbar = tqdm(total=len(futures), desc="处理帧", unit="帧")
            for future in as_completed(futures):
                result = future.result()
                if result:
                    frame_idx, result_img, color_map = result
                    processed_frames[frame_idx] = (result_img, color_map)
                pbar.update(1)
            pbar.close()
        
        # 按顺序排序
        sorted_frames = [processed_frames[i] for i in sorted(processed_frames.keys())]
        
        if not sorted_frames:
            raise ValueError("没有成功处理任何帧")
        
        print(f"\n✅ 成功处理 {len(sorted_frames)} 帧")
        
        # 保存处理后的帧为图片（可选）
        output_dir = os.path.splitext(output_path)[0] + "_frames"
        os.makedirs(output_dir, exist_ok=True)
        
        for i, (result_img, _) in enumerate(sorted_frames):
            frame_path = os.path.join(output_dir, f"frame_{i:06d}.png")
            result_bgr = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(frame_path, result_bgr)
        
        print(f"✅ 帧图片已保存到: {output_dir}")
        
        # 合成视频
        self.combine_frames_to_video(
            [img for img, _ in sorted_frames], 
            output_path, 
            output_fps,
            output_size
        )
        
        # 生成颜色映射序列（用于Minecraft）
        color_maps = [cm for _, cm in sorted_frames]
        self.save_color_sequence(color_maps, output_path)
        
        return sorted_frames
    
    def combine_frames_to_video(self, frames, output_path, fps, output_size):
        """将帧合成为视频"""
        print(f"\n🎥 正在合成视频...")
        
        if not frames:
            raise ValueError("没有帧可以合成")
        
        # 确保所有帧尺寸一致
        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        
        for frame in tqdm(frames, desc="合成视频", unit="帧"):
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
        
        out.release()
        print(f"✅ 视频已保存到: {output_path}")
    
    def save_color_sequence(self, color_maps, output_path):
        """保存颜色序列（用于Minecraft动画）"""
        sequence_data = {
            "total_frames": len(color_maps),
            "frame_width": color_maps[0].shape[1],
            "frame_height": color_maps[0].shape[0],
            "frames": [cm.tolist() for cm in color_maps],
            "palette": [{"id": i, "name": color[3], "rgb": color[:3]} 
                       for i, color in enumerate(self.converter.minecraft_colors)]
        }
        
        json_path = os.path.splitext(output_path)[0] + "_sequence.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(sequence_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 颜色序列已保存到: {json_path}")
    
    def create_minecraft_animation_commands(self, color_maps, start_x=0, start_y=64, start_z=0):
        """生成Minecraft动画命令"""
        commands = []
        height, width = color_maps[0].shape
        
        commands.append("# Minecraft地图画动画生成命令")
        commands.append(f"# 总帧数: {len(color_maps)}")
        commands.append(f"# 尺寸: {width}x{height}")
        commands.append("")
        
        wool_colors = {
            0: "green", 1: "light_gray", 2: "gray", 3: "red", 4: "blue", 
            5: "gray", 6: "green", 7: "white", 8: "light_blue", 9: "brown",
            10: "gray", 11: "light_blue", 12: "brown", 13: "white", 14: "orange",
            15: "purple", 16: "light_blue", 17: "yellow", 18: "lime", 19: "pink",
            20: "gray", 21: "light_gray", 22: "cyan", 23: "purple", 24: "blue",
            25: "brown", 26: "green", 27: "red", 28: "black", 29: "yellow",
            30: "cyan", 31: "blue", 32: "black", 33: "green", 34: "brown",
            35: "red", 36: "brown", 37: "brown", 38: "brown", 39: "purple",
            40: "yellow", 41: "green", 42: "red", 43: "brown", 44: "brown",
            45: "gray", 46: "magenta", 47: "purple", 48: "brown", 49: "green",
            50: "red", 51: "black", 52: "red", 53: "green", 54: "red",
            55: "cyan", 56: "magenta", 57: "lime", 58: "gray", 59: "white"
        }
        
        # 为每一帧创建命令
        for frame_idx, color_map in enumerate(color_maps):
            commands.append(f"\n# 第 {frame_idx + 1} 帧")
            for y in range(height):
                for x in range(width):
                    color_id = color_map[y, x]
                    wool_color = wool_colors.get(color_id, "white")
                    commands.append(
                        f"setblock {start_x + x} {start_y + frame_idx} {start_z + y} "
                        f"minecraft:{wool_color}_wool"
                    )
        
        return commands

class MenuSystem:
    def __init__(self):
        self.converter = MinecraftMapArtConverter()
        self.video_processor = VideoProcessor(self.converter)
        self.current_image = None
        self.current_color_map = None
        self.current_video_frames = None
        
    def clear_screen(self):
        """清屏"""
        os.system('cls' if os.name == 'nt' else 'clear')
    
    def print_header(self):
        """打印标题"""
        print("=" * 60)
        print("   Minecraft 地图画转换工具  v2.0 - 视频版")
        print("=" * 60)
        print()
    
    def print_menu(self):
        """打印主菜单"""
        print("请选择操作:")
        print("  [1] 📁 选择图片文件")
        print("  [2] 🎬 选择视频文件")
        print("  [3] 🎨 转换图片为地图画")
        print("  [4] 🎥 转换视频为地图画动画")
        print("  [5] 💾 保存结果")
        print("  [6] 📊 查看颜色统计")
        print("  [7] 🎮 生成Minecraft命令")
        print("  [8] 🖼️  生成调色板参考图")
        print("  [9] ⚙️  设置选项")
        print("  [10] 📖 使用说明")
        print("  [0] 🚪 退出程序")
        print()
        print("-" * 60)
    
    def select_video(self):
        """选择视频文件"""
        print("\n🎬 选择视频文件")
        print("支持的格式: MP4, AVI, MOV, MKV, WEBM, FLV")
        print()
        
        files = [f for f in os.listdir('.') 
                if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'))]
        
        if files:
            print("当前目录下的视频文件:")
            for i, file in enumerate(files[:10], 1):
                size_mb = os.path.getsize(file) / (1024 * 1024)
                print(f"  [{i}] {file} ({size_mb:.1f} MB)")
            if len(files) > 10:
                print(f"  ... 还有 {len(files) - 10} 个文件")
            print()
        
        file_path = input("请输入视频路径 (或直接输入数字选择): ").strip()
        
        if file_path.isdigit() and files:
            idx = int(file_path) - 1
            if 0 <= idx < len(files):
                file_path = files[idx]
        
        if os.path.exists(file_path):
            self.current_video_path = file_path
            print(f"✅ 已选择: {file_path}")
            
            # 读取视频信息
            cap = cv2.VideoCapture(file_path)
            if cap.isOpened():
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                duration = total_frames / fps if fps > 0 else 0
                
                print(f"   分辨率: {width}x{height}")
                print(f"   总帧数: {total_frames}")
                print(f"   FPS: {fps:.2f}")
                print(f"   时长: {duration:.1f} 秒")
                cap.release()
        else:
            print("❌ 文件不存在!")
            self.current_video_path = None
        
        input("\n按回车键继续...")
    
    def convert_video(self):
        """转换视频"""
        if not hasattr(self, 'current_video_path') or not self.current_video_path:
            print("❌ 请先选择视频文件!")
            input("按回车键继续...")
            return
        
        print("\n🎥 转换视频为地图画动画")
        print("\n视频转换设置:")
        
        width = input("  输出宽度 (默认 64): ").strip()
        width = int(width) if width.isdigit() else 64
        
        height = input("  输出高度 (默认 64): ").strip()
        height = int(height) if height.isdigit() else 64
        
        sample_rate = input("  帧采样率 (每N帧取1帧, 默认 2): ").strip()
        sample_rate = int(sample_rate) if sample_rate.isdigit() else 2
        
        max_frames = input("  最大处理帧数 (直接回车处理全部): ").strip()
        max_frames = int(max_frames) if max_frames.isdigit() else None
        
        dither = input("  使用抖动算法? (y/n, 默认 y): ").strip().lower()
        dither = dither != 'n'
        
        threads = input(f"  线程数 (默认 {self.video_processor.max_workers}): ").strip()
        if threads.isdigit():
            self.video_processor.max_workers = int(threads)
        
        print("\n⏳ 正在转换视频...")
        print("   这可能需要一些时间，请耐心等待...")
        
        try:
            start_time = time.time()
            
            output_name = os.path.splitext(os.path.basename(self.current_video_path))[0]
            output_path = f"{output_name}_minecraft_animation.mp4"
            
            self.current_video_frames = self.video_processor.process_video(
                self.current_video_path,
                output_path,
                output_size=(width, height),
                dither=dither,
                sample_rate=sample_rate,
                max_frames=max_frames
            )
            
            elapsed_time = time.time() - start_time
            print(f"\n✅ 视频转换完成! 总耗时: {elapsed_time:.2f} 秒")
            print(f"   输出文件: {output_path}")
            
        except Exception as e:
            print(f"❌ 视频转换失败: {e}")
        
        input("\n按回车键继续...")
    
    def generate_video_commands(self):
        """生成视频动画的Minecraft命令"""
        if not hasattr(self, 'current_video_frames') or not self.current_video_frames:
            print("❌ 请先转换视频!")
            input("按回车键继续...")
            return
        
        print("\n🎮 生成Minecraft动画命令")
        
        print("\n放置位置设置:")
        start_x = input("  X坐标 (默认 0): ").strip()
        start_x = int(start_x) if start_x else 0
        
        start_y = input("  Y坐标 (默认 64): ").strip()
        start_y = int(start_y) if start_y else 64
        
        start_z = input("  Z坐标 (默认 0): ").strip()
        start_z = int(start_z) if start_z else 0
        
        output_dir = input("输出目录 (默认 commands): ").strip()
        output_dir = output_dir if output_dir else "commands"
        os.makedirs(output_dir, exist_ok=True)
        
        color_maps = [cm for _, cm in self.current_video_frames]
        commands = self.video_processor.create_minecraft_animation_commands(
            color_maps, start_x, start_y, start_z
        )
        
        output_file = os.path.join(output_dir, "minecraft_animation_commands.txt")
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(commands))
        
        print(f"\n✅ 已生成 {len(commands)} 条命令")
        print(f"   总帧数: {len(color_maps)}")
        print(f"   每帧尺寸: {color_maps[0].shape[1]}x{color_maps[0].shape[0]}")
        print(f"✅ 命令已保存到: {output_file}")
        
        input("\n按回车键继续...")
    
    def run(self):
        """运行主程序"""
        while True:
            self.clear_screen()
            self.print_header()
            
            # 显示当前状态
            print("当前状态:")
            if hasattr(self, 'current_image_path') and self.current_image_path:
                print(f"  📁 图片: {os.path.basename(self.current_image_path)}")
            if hasattr(self, 'current_video_path') and self.current_video_path:
                print(f"  🎬 视频: {os.path.basename(self.current_video_path)}")
            if hasattr(self, 'current_video_frames') and self.current_video_frames:
                print(f"  🎥 视频帧: {len(self.current_video_frames)} 帧")
            if not hasattr(self, 'current_image_path') and not hasattr(self, 'current_video_path'):
                print("  ⚠️  未选择任何文件")
            
            print()
            self.print_menu()
            
            choice = input("\n请输入选项 [0-10]: ").strip()
            
            if choice == '1':
                self.select_file()
            elif choice == '2':
                self.select_video()
            elif choice == '3':
                self.convert_image()
            elif choice == '4':
                self.convert_video()
            elif choice == '5':
                self.save_results()
            elif choice == '6':
                self.show_color_stats()
            elif choice == '7':
                subchoice = input("生成命令类型 [1]图片 [2]视频动画: ").strip()
                if subchoice == '1':
                    self.generate_commands()
                elif subchoice == '2':
                    self.generate_video_commands()
                else:
                    print("❌ 无效选项")
            elif choice == '8':
                self.generate_palette()
            elif choice == '9':
                self.settings()
            elif choice == '10':
                self.show_help()
            elif choice == '0':
                print("\n感谢使用！再见！")
                break
            else:
                print("\n❌ 无效选项，请重新选择")
                time.sleep(1)
    
    # 保留原有的图片处理方法
    def select_file(self):
        """选择图片文件"""
        print("\n📁 选择图片文件")
        files = [f for f in os.listdir('.') 
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp', '.gif'))]
        
        if files:
            print("当前目录下的图片文件:")
            for i, file in enumerate(files[:10], 1):
                print(f"  [{i}] {file}")
            print()
        
        file_path = input("请输入图片路径 (或直接输入数字选择): ").strip()
        
        if file_path.isdigit() and files:
            idx = int(file_path) - 1
            if 0 <= idx < len(files):
                file_path = files[idx]
        
        if os.path.exists(file_path):
            self.current_image_path = file_path
            print(f"✅ 已选择: {file_path}")
            img = cv2.imread(file_path)
            if img is not None:
                h, w = img.shape[:2]
                size_kb = os.path.getsize(file_path) / 1024
                print(f"   尺寸: {w}x{h} 像素")
                print(f"   大小: {size_kb:.1f} KB")
        else:
            print("❌ 文件不存在!")
            self.current_image_path = None
        
        input("\n按回车键继续...")
    
    def convert_image(self):
        """转换图片"""
        if not hasattr(self, 'current_image_path') or not self.current_image_path:
            print("❌ 请先选择图片文件!")
            input("按回车键继续...")
            return
        
        print("\n🎨 转换图片为地图画")
        print("\n转换设置:")
        width = input("  宽度 (默认 128): ").strip()
        width = int(width) if width.isdigit() else 128
        
        height = input("  高度 (默认 128): ").strip()
        height = int(height) if height.isdigit() else 128
        
        dither = input("  使用抖动算法? (y/n, 默认 y): ").strip().lower()
        dither = dither != 'n'
        
        keep_ratio = input("  保持宽高比? (y/n, 默认 y): ").strip().lower()
        keep_ratio = keep_ratio != 'n'
        
        print("\n⏳ 正在转换图片...")
        
        try:
            start_time = time.time()
            self.current_result, self.current_color_map = self.converter.image_to_map_colors(
                self.current_image_path,
                output_size=(width, height),
                dither=dither,
                keep_aspect_ratio=keep_ratio
            )
            elapsed_time = time.time() - start_time
            
            print(f"✅ 转换完成! 耗时: {elapsed_time:.2f} 秒")
            print(f"   输出尺寸: {self.current_color_map.shape[1]}x{self.current_color_map.shape[0]}")
            print(f"   使用颜色数: {len(np.unique(self.current_color_map))}")
            
        except Exception as e:
            print(f"❌ 转换失败: {e}")
        
        input("\n按回车键继续...")
    
    def save_results(self):
        """保存结果"""
        if not hasattr(self, 'current_result') or self.current_result is None:
            print("❌ 请先转换图片!")
            input("按回车键继续...")
            return
        
        print("\n💾 保存结果")
        print("选择保存格式:")
        print("  [1] PNG图片")
        print("  [2] JSON蓝图")
        print("  [3] Litematica格式")
        print("  [4] 全部格式")
        print("  [0] 返回")
        
        choice = input("\n请选择: ").strip()
        
        output_dir = input("输出目录 (默认 output): ").strip()
        output_dir = output_dir if output_dir else "output"
        os.makedirs(output_dir, exist_ok=True)
        
        base_name = os.path.splitext(os.path.basename(self.current_image_path))[0]
        
        try:
            if choice in ['1', '4']:
                png_path = os.path.join(output_dir, f"{base_name}_mapart.png")
                self.converter.save_result(self.current_result, png_path)
            
            if choice in ['2', '4']:
                json_path = os.path.join(output_dir, f"{base_name}_schematic.json")
                self.converter.create_schematic(self.current_color_map, json_path)
                print(f"✅ JSON蓝图已保存到: {json_path}")
            
            if choice in ['3', '4']:
                litematic_path = os.path.join(output_dir, f"{base_name}_litematic.json")
                self.converter.create_litematic(self.current_color_map, litematic_path, base_name)
                print(f"✅ Litematica数据已保存到: {litematic_path}")
            
            print(f"\n✅ 所有文件已保存到: {output_dir}")
            
        except Exception as e:
            print(f"❌ 保存失败: {e}")
        
        input("\n按回车键继续...")
    
    def show_color_stats(self):
        """显示颜色统计"""
        if not hasattr(self, 'current_color_map') or self.current_color_map is None:
            print("❌ 请先转换图片!")
            input("按回车键继续...")
            return
        
        print("\n📊 颜色使用统计")
        print("-" * 60)
        
        unique_colors, counts = np.unique(self.current_color_map, return_counts=True)
        total_pixels = np.sum(counts)
        
        print(f"总像素数: {total_pixels}")
        print(f"使用颜色数: {len(unique_colors)} / 60")
        print("\n使用最多的10种颜色:")
        print("  序号 | 颜色名称      | 数量  | 占比")
        print("-" * 40)
        
        sorted_indices = np.argsort(counts)[::-1]
        
        for i in range(min(10, len(unique_colors))):
            color_idx = unique_colors[sorted_indices[i]]
            count = counts[sorted_indices[i]]
            percentage = count / total_pixels * 100
            color_name = self.converter.minecraft_colors[color_idx][3]
            print(f"  {color_idx:3d}  | {color_name:12s} | {count:5d} | {percentage:5.1f}%")
        
        input("\n按回车键继续...")
    
    def generate_commands(self):
        """生成Minecraft命令"""
        if not hasattr(self, 'current_color_map') or self.current_color_map is None:
            print("❌ 请先转换图片!")
            input("按回车键继续...")
            return
        
        print("\n🎮 生成Minecraft命令")
        print("\n放置位置设置:")
        start_x = input("  X坐标 (默认 0): ").strip()
        start_x = int(start_x) if start_x else 0
        
        start_y = input("  Y坐标 (默认 64): ").strip()
        start_y = int(start_y) if start_y else 64
        
        start_z = input("  Z坐标 (默认 0): ").strip()
        start_z = int(start_z) if start_z else 0
        
        map_id = input("  地图ID (默认 1): ").strip()
        map_id = int(map_id) if map_id else 1
        
        output_dir = input("输出目录 (默认 commands): ").strip()
        output_dir = output_dir if output_dir else "commands"
        os.makedirs(output_dir, exist_ok=True)
        
        commands = self.converter.create_minecraft_commands(
            self.current_color_map, start_x, start_y, start_z, map_id
        )
        
        output_file = os.path.join(output_dir, "minecraft_commands.txt")
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(commands))
        
        print(f"\n✅ 已生成 {len(commands)} 条命令")
        print(f"✅ 命令已保存到: {output_file}")
        
        input("\n按回车键继续...")
    
    def generate_palette(self):
        """生成调色板参考图"""
        print("\n🖼️  生成调色板参考图")
        output_file = input("输出文件名 (默认 minecraft_palette.png): ").strip()
        output_file = output_file if output_file else "minecraft_palette.png"
        
        try:
            self.converter.create_color_palette_image(output_file)
        except Exception as e:
            print(f"❌ 生成失败: {e}")
        
        input("\n按回车键继续...")
    
    def settings(self):
        """设置选项"""
        print("\n⚙️  设置选项")
        print("\n当前设置:")
        print(f"  最大线程数: {self.video_processor.max_workers}")
        print(f"  颜色缓存大小: {len(self.converter.color_cache)}")
        
        print("\n修改设置:")
        change = input("是否修改线程数? (y/n): ").strip().lower()
        if change == 'y':
            threads = input(f"  请输入线程数 (当前 {self.video_processor.max_workers}): ").strip()
            if threads.isdigit() and int(threads) > 0:
                self.video_processor.max_workers = int(threads)
                print(f"✅ 线程数已更新为: {self.video_processor.max_workers}")
        
        input("\n按回车键继续...")
    
    def show_help(self):
        """显示帮助信息"""
        print("\n📖 使用说明")
        print("=" * 60)
        print("Minecraft地图画转换工具 v2.0 - 视频版")
        print("=" * 60)
        print()
        print("✨ 新功能: 视频转换")
        print("  • 支持将视频转换为地图画动画")
        print("  • 多线程并行处理，大幅提升速度")
        print("  • 可调节帧采样率，控制输出长度")
        print("  • 生成颜色序列JSON文件")
        print("  • 生成Minecraft动画放置命令")
        print()
        print("🎬 视频转换流程:")
        print("  1. 选择视频文件 (选项2)")
        print("  2. 设置输出尺寸、采样率等参数")
        print("  3. 等待多线程处理完成")
        print("  4. 自动生成动画视频和帧图片")
        print("  5. 生成Minecraft动画命令")
        print()
        print("⚡ 性能优化:")
        print("  • 自动检测CPU核心数，默认使用全部核心")
        print("  • 颜色匹配缓存，避免重复计算")
        print("  • 可手动调节线程数")
        print("  • 进度条显示处理状态")
        print()
        print("📁 输出文件:")
        print("  • [视频名]_minecraft_animation.mp4 - 转换后的动画")
        print("  • [视频名]_frames/ - 每一帧的图片")
        print("  • [视频名]_sequence.json - 颜色序列数据")
        print("  • minecraft_animation_commands.txt - 游戏命令")
        print("=" * 60)
        
        input("\n按回车键继续...")

def main():
    """主函数"""
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description='将图片/视频转换为Minecraft地图画')
        parser.add_argument('input', nargs='?', help='输入文件路径')
        parser.add_argument('-o', '--output', default='output', help='输出文件夹路径')
        parser.add_argument('-s', '--size', type=int, nargs=2, default=[128, 128], 
                          help='输出尺寸 (宽 高)，最大128x128')
        parser.add_argument('--no-dither', action='store_true', help='不使用抖动算法')
        parser.add_argument('--no-keep-ratio', action='store_true', help='不保持宽高比')
        parser.add_argument('--format', choices=['png', 'json', 'commands', 'video', 'all'], 
                          default='all', help='输出格式')
        parser.add_argument('--video', action='store_true', help='视频模式')
        parser.add_argument('--sample-rate', type=int, default=2, help='视频帧采样率')
        parser.add_argument('--max-frames', type=int, help='最大处理帧数')
        parser.add_argument('--threads', type=int, help='线程数')
        parser.add_argument('--menu', action='store_true', help='启动交互式菜单')
        
        args = parser.parse_args()
        
        if args.menu or not args.input:
            menu = MenuSystem()
            menu.run()
        else:
            converter = MinecraftMapArtConverter()
            
            if args.video or args.input.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv')):
                # 视频处理模式
                video_processor = VideoProcessor(converter, args.threads)
                print(f"🎬 视频处理模式 - 使用 {video_processor.max_workers} 个线程")
                
                output_path = args.output
                if os.path.isdir(args.output):
                    base_name = os.path.splitext(os.path.basename(args.input))[0]
                    output_path = os.path.join(args.output, f"{base_name}_animation.mp4")
                
                video_processor.process_video(
                    args.input,
                    output_path,
                    output_size=tuple(args.size),
                    dither=not args.no_dither,
                    sample_rate=args.sample_rate,
                    max_frames=args.max_frames
                )
            else:
                # 图片处理模式
                print(f"🖼️ 图片处理模式")
                os.makedirs(args.output, exist_ok=True)
                
                result_image, color_map = converter.image_to_map_colors(
                    args.input, 
                    output_size=tuple(args.size),
                    dither=not args.no_dither,
                    keep_aspect_ratio=not args.no_keep_ratio
                )
                
                base_name = os.path.splitext(os.path.basename(args.input))[0]
                
                if args.format in ['png', 'all']:
                    png_path = os.path.join(args.output, f"{base_name}_minecraft_map.png")
                    converter.save_result(result_image, png_path)
                
                if args.format in ['json', 'all']:
                    json_path = os.path.join(args.output, f"{base_name}_schematic.json")
                    converter.create_schematic(color_map, json_path)
                    print(f"✅ 蓝图数据已保存到: {json_path}")
                
                if args.format in ['commands', 'all']:
                    commands = converter.create_minecraft_commands(color_map)
                    cmd_path = os.path.join(args.output, f"{base_name}_commands.txt")
                    with open(cmd_path, 'w', encoding='utf-8') as f:
                        f.write('\n'.join(commands))
                    print(f"✅ Minecraft命令已保存到: {cmd_path}")
                
                unique_colors = np.unique(color_map)
                print(f"\n✅ 转换完成!")
                print(f"   输出尺寸: {color_map.shape[1]}x{color_map.shape[0]}")
                print(f"   使用颜色数: {len(unique_colors)}")
    else:
        menu = MenuSystem()
        menu.run()
    
    return 0

if __name__ == "__main__":
    sys.exit(main())