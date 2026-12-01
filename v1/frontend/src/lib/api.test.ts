import { describe,it,expect,vi,afterEach } from 'vitest';
import { time,api } from './api';
describe('time navigation',()=>{
 it('formats actual timestamps and clamps negative input',()=>{expect(time(65.9)).toBe('1:05');expect(time(3661)).toBe('1:01:01');expect(time(-1)).toBe('0:00')});
});
describe('API errors',()=>{
 afterEach(()=>vi.unstubAllGlobals());
 it('surfaces backend validation errors',async()=>{vi.stubGlobal('fetch',vi.fn().mockResolvedValue({ok:false,status:422,json:async()=>({detail:'Missing transcript'})}));await expect(api('/test')).rejects.toThrow('Missing transcript')});
 it('accepts successful empty deletion',async()=>{vi.stubGlobal('fetch',vi.fn().mockResolvedValue({ok:true,status:204}));expect(await api('/test',{method:'DELETE'})).toBeUndefined()});
});
