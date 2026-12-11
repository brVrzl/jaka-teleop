import os, socket, subprocess, threading, json
from pathlib import Path
root=Path(__file__).resolve().parent
subprocess.run(['cc','-shared','-fPIC','-Wall','-Wextra','-Werror',str(root/'compat.c'),'-ldl','-o',str(root/'compat.so')],check=True)
source=root/'sender.c'
source.write_text('''#include <sys/socket.h>
#include <arpa/inet.h>
#include <string.h>
#include <unistd.h>
int main(int argc,char**argv){if(argc!=2)return 2;int fd=socket(AF_INET,SOCK_STREAM,0);struct sockaddr_in a={0};a.sin_family=AF_INET;a.sin_port=htons(10001);inet_pton(AF_INET,"127.0.0.1",&a.sin_addr);if(connect(fd,(void*)&a,sizeof(a)))return 3;struct iovec i={argv[1],strlen(argv[1])};struct msghdr m={0};m.msg_iov=&i;m.msg_iovlen=1;long n=sendmsg(fd,&m,0);close(fd);return n==(long)strlen(argv[1])?0:4;}''')
subprocess.run(['cc',str(source),'-o',str(root/'sender')],check=True)
cases=[('{"cmdName":"set_edg_stat_port","ip":"192.168.71.19","port":-999}',True),('{"cmdName":"set_edg_stat_port","ip":"192.168.71.19","port":10010}',True),('{"cmdName":"get_version"}',False),('{"cmdName":"set_edg_stat_port","ip":"192.168.71.19","port":10010,"mode":1}',False),('{"cmdName":"set_edg_stat_port","ip":"0.0.0.0","port":0}',False)]
for request,change in cases:
 with socket.socket() as server:
  server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);server.bind(('127.0.0.1',10001));server.listen();server.settimeout(5)
  env={**os.environ,'LD_PRELOAD':str(root/'compat.so'),'JAKA_EDG_COMPAT_IP':'127.0.0.1','JAKA_EDG_COMPAT_CLIENT_IP':'192.168.71.19'}
  proc=subprocess.Popen([str(root/'sender'),request],env=env)
  with server.accept()[0] as conn:
   conn.settimeout(5);data=b''
   while True:
    part=conn.recv(4096)
    if not part:break
    data+=part
  assert proc.wait(timeout=5)==0
  expected=('{"mode":0,'+request[1:]) if change else request
  assert data.decode()==expected,(data,expected)
print('EDG_MODE_OFFLINE=PASS; no controller connection performed')
